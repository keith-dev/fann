#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "doublefann.h"

namespace {

// Owning handles, so an ASSERT that returns early still releases the network and data.
using Net = std::unique_ptr<struct fann, decltype(&fann_destroy)>;
using TrainData = std::unique_ptr<struct fann_train_data, decltype(&fann_destroy_train)>;

// fann_create_* seeds rand() from /dev/urandom (or the clock); reseed and redraw so every run
// starts from the same weights.
void deterministic_weights(struct fann *ann, unsigned int seed) {
  std::srand(seed);
  fann_randomize_weights(ann, -0.5, 0.5);
}

// Holds nullptr if fann_create_standard fails; callers must check.
Net make_net(unsigned int num_input, unsigned int num_hidden, unsigned int num_output,
             enum fann_activationfunc_enum output_activation, fann_type output_steepness,
             enum fann_errorfunc_enum error_function) {
  Net ann(fann_create_standard(3, num_input, num_hidden, num_output), &fann_destroy);
  if (ann == nullptr) {
    return ann;
  }
  fann_set_activation_function_hidden(ann.get(), FANN_SIGMOID_SYMMETRIC);
  fann_set_activation_function_output(ann.get(), output_activation);
  fann_set_activation_steepness_output(ann.get(), output_steepness);
  fann_set_train_error_function(ann.get(), error_function);
  deterministic_weights(ann.get(), 1);
  return ann;
}

std::vector<fann_type> weights_of(const struct fann *ann) {
  return std::vector<fann_type>(ann->weights, ann->weights + ann->total_connections);
}

double bce(double prob, double target) {
  return -(target * std::log(prob) + (1.0 - target) * std::log(1.0 - prob));
}

// The loss whose gradient FANN_ERRORFUNC_CROSS_ENTROPY propagates, computed independently of
// the library's training code.
double cross_entropy(enum fann_activationfunc_enum activation, const fann_type *output,
                     const fann_type *target, unsigned int num_output) {
  double loss = 0.0;
  for (unsigned int i = 0; i < num_output; ++i) {
    switch (activation) {
      case FANN_SOFTMAX:
        loss -= target[i] * std::log(output[i]);
        break;
      case FANN_SIGMOID:
        loss += bce(output[i], target[i]);
        break;
      case FANN_SIGMOID_SYMMETRIC:
        loss += bce((output[i] + 1.0) / 2.0, (target[i] + 1.0) / 2.0);
        break;
      default:
        ADD_FAILURE() << "no reference loss for activation " << static_cast<int>(activation);
    }
  }
  return loss;
}

// NaN on failure, so any comparison made with the result fails too.
double loss_at(struct fann *ann, enum fann_activationfunc_enum activation, fann_type *input,
               const fann_type *target) {
  fann_type *output = fann_run(ann, input);
  if (output == nullptr) {
    ADD_FAILURE() << "fann_run returned null";
    return std::numeric_limits<double>::quiet_NaN();
  }
  return cross_entropy(activation, output, target, fann_get_num_output(ann));
}

// One incremental step with learning rate 1 and no momentum moves each weight by exactly
// -dLoss/dweight, so the step can be compared with central differences of the reference loss.
// Infinity on failure, so the caller's bound check fails.
double max_gradient_error(enum fann_activationfunc_enum activation, fann_type *input,
                          const fann_type *target) {
  const double eps = 1e-6;
  Net ann = make_net(3, 4, 3, activation, 0.7, FANN_ERRORFUNC_CROSS_ENTROPY);
  if (ann == nullptr) {
    ADD_FAILURE() << "fann_create_standard returned null";
    return std::numeric_limits<double>::infinity();
  }
  fann_set_learning_rate(ann.get(), 1.0f);
  fann_set_learning_momentum(ann.get(), 0.0f);

  std::vector<fann_type> before = weights_of(ann.get());
  std::vector<double> numeric(before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    fann_type saved = ann->weights[i];
    ann->weights[i] = saved + eps;
    double plus = loss_at(ann.get(), activation, input, target);
    ann->weights[i] = saved - eps;
    double minus = loss_at(ann.get(), activation, input, target);
    ann->weights[i] = saved;
    numeric[i] = -(plus - minus) / (2.0 * eps);
  }

  // fann_train only reads desired_output; its C signature just lacks the const.
  fann_train(ann.get(), input, const_cast<fann_type *>(target));

  double worst = 0.0;
  for (std::size_t i = 0; i < before.size(); ++i) {
    double analytic = ann->weights[i] - before[i];
    double scale = std::fabs(analytic) + std::fabs(numeric[i]);
    if (scale > 1e-9) {
      worst = std::fmax(worst, std::fabs(analytic - numeric[i]) / scale);
    }
  }
  return worst;
}

}  // namespace

TEST(FannTestSoftmax, OutputsArePositiveAndSumToOne) {
  Net ann = make_net(3, 5, 4, FANN_SOFTMAX, 0.5, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);
  fann_type input[3] = {0.3, -1.2, 2.0};

  fann_type *output = fann_run(ann.get(), input);
  ASSERT_NE(output, nullptr);
  const unsigned int num_output = fann_get_num_output(ann.get());
  double total = 0.0;
  for (unsigned int i = 0; i < num_output; ++i) {
    EXPECT_GT(output[i], 0.0);
    EXPECT_LT(output[i], 1.0);
    total += output[i];
  }
  EXPECT_NEAR(total, 1.0, 1e-12);
  EXPECT_EQ(fann_get_errno((struct fann_error *)ann.get()), FANN_E_NO_ERROR);
}

// fann_run clamps steepness*sum to 150/steepness, so a small steepness lets 2*steepness*sum
// pass the ~709 where exp() overflows a double.
TEST(FannTestSoftmax, LargeSumsDoNotOverflow) {
  Net ann = make_net(2, 5, 3, FANN_SOFTMAX, 0.1, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);
  fann_randomize_weights(ann.get(), 900.0, 1000.0);
  fann_type input[2] = {20.0, 20.0};

  fann_type *output = fann_run(ann.get(), input);
  ASSERT_NE(output, nullptr);
  const unsigned int num_output = fann_get_num_output(ann.get());
  double total = 0.0;
  for (unsigned int i = 0; i < num_output; ++i) {
    EXPECT_TRUE(std::isfinite(output[i]));
    total += output[i];
  }
  EXPECT_NEAR(total, 1.0, 1e-12);
}

TEST(FannTestSoftmax, CrossEntropyGradientMatchesFiniteDifferences) {
  fann_type input[3] = {0.4, -0.7, 0.9};
  fann_type one_hot[3] = {0.0, 1.0, 0.0};
  fann_type binary[3] = {1.0, 0.0, 1.0};
  fann_type symmetric[3] = {1.0, -1.0, 1.0};

  EXPECT_LT(max_gradient_error(FANN_SOFTMAX, input, one_hot), 1e-6);
  EXPECT_LT(max_gradient_error(FANN_SIGMOID, input, binary), 1e-6);
  EXPECT_LT(max_gradient_error(FANN_SIGMOID_SYMMETRIC, input, symmetric), 1e-6);
}

TEST(FannTestSoftmax, SoftmaxRejectsOtherErrorFunctions) {
  fann_type input[2] = {0.5, 0.5};
  fann_type target[2] = {1.0, 0.0};
  const enum fann_errorfunc_enum others[] = {FANN_ERRORFUNC_LINEAR, FANN_ERRORFUNC_TANH};

  for (enum fann_errorfunc_enum error_function : others) {
    Net ann = make_net(2, 3, 2, FANN_SOFTMAX, 0.5, error_function);
    ASSERT_NE(ann, nullptr);
    fann_set_error_log((struct fann_error *)ann.get(), NULL);
    // With no momentum, an incremental step driven by all-zero errors can't move a weight.
    fann_set_learning_momentum(ann.get(), 0.0f);
    std::vector<fann_type> before = weights_of(ann.get());

    fann_train(ann.get(), input, target);

    EXPECT_EQ(fann_get_errno((struct fann_error *)ann.get()), FANN_E_CANT_USE_ERRORFUNC);
    EXPECT_EQ(weights_of(ann.get()), before);
  }
}

TEST(FannTestSoftmax, CrossEntropyRejectsUnsupportedOutputs) {
  fann_type input[2] = {0.5, 0.5};
  fann_type target[1] = {1.0};
  Net ann = make_net(2, 3, 1, FANN_LINEAR, 0.5, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);
  fann_set_error_log((struct fann_error *)ann.get(), NULL);
  // With no momentum, an incremental step driven by all-zero errors can't move a weight.
  fann_set_learning_momentum(ann.get(), 0.0f);
  std::vector<fann_type> before = weights_of(ann.get());

  fann_train(ann.get(), input, target);

  EXPECT_EQ(fann_get_errno((struct fann_error *)ann.get()), FANN_E_CANT_USE_ERRORFUNC);
  EXPECT_EQ(weights_of(ann.get()), before);
}

// Values that aren't enumerators can arrive from a .net file. Neither enum has a fixed
// underlying type, so C++ can only convert values within its bit width (0..3 for the error
// functions, 0..31 for the activation functions). 3 and 21 are the first non-enumerators: within
// those widths, and exactly one past the end of each name table.
const enum fann_errorfunc_enum bad_error_function = static_cast<enum fann_errorfunc_enum>(3);
const enum fann_activationfunc_enum bad_activation = static_cast<enum fann_activationfunc_enum>(21);

// The error report must not index past the name tables (the sanitizer build catches that if it
// regresses).
TEST(FannTestSoftmax, OutOfRangeEnumsAreReported) {
  fann_type input[2] = {0.5, 0.5};
  fann_type target[2] = {1.0, 0.0};

  Net softmax = make_net(2, 3, 2, FANN_SOFTMAX, 0.5, bad_error_function);
  ASSERT_NE(softmax, nullptr);
  fann_set_error_log((struct fann_error *)softmax.get(), NULL);
  fann_train(softmax.get(), input, target);
  EXPECT_EQ(fann_get_errno((struct fann_error *)softmax.get()), FANN_E_CANT_USE_ERRORFUNC);

  Net unknown = make_net(2, 3, 2, bad_activation, 0.5, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(unknown, nullptr);
  fann_set_error_log((struct fann_error *)unknown.get(), NULL);
  fann_train(unknown.get(), input, target);
  EXPECT_EQ(fann_get_errno((struct fann_error *)unknown.get()), FANN_E_CANT_USE_ERRORFUNC);
}

// Before the error-function switch, any value other than LINEAR took the TANH path.
TEST(FannTestSoftmax, OutOfRangeErrorFunctionTrainsLikeTanh) {
  fann_type input[2] = {0.5, 0.5};
  fann_type target[2] = {1.0, 0.0};
  Net tanh_net = make_net(2, 3, 2, FANN_SIGMOID, 0.5, FANN_ERRORFUNC_TANH);
  ASSERT_NE(tanh_net, nullptr);
  Net unknown = make_net(2, 3, 2, FANN_SIGMOID, 0.5, bad_error_function);
  ASSERT_NE(unknown, nullptr);
  std::vector<fann_type> before = weights_of(unknown.get());

  fann_train(tanh_net.get(), input, target);
  fann_train(unknown.get(), input, target);

  EXPECT_EQ(fann_get_errno((struct fann_error *)unknown.get()), FANN_E_NO_ERROR);
  EXPECT_NE(weights_of(unknown.get()), before);
  EXPECT_EQ(weights_of(unknown.get()), weights_of(tanh_net.get()));
}

TEST(FannTestSoftmax, SoftmaxRejectedInHiddenLayer) {
  Net ann = make_net(2, 3, 2, FANN_SOFTMAX, 0.5, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);
  fann_set_error_log((struct fann_error *)ann.get(), NULL);
  fann_set_activation_function_hidden(ann.get(), FANN_SOFTMAX);
  fann_type input[2] = {0.5, 0.5};

  EXPECT_NE(fann_run(ann.get(), input), nullptr);

  EXPECT_EQ(fann_get_errno((struct fann_error *)ann.get()), FANN_E_CANT_USE_ACTIVATION);
}

// Three separable classes; covers the batch path (RPROP is the default algorithm) as well as
// the incremental path exercised by the gradient check.
TEST(FannTestSoftmax, TrainsThreeClassClassifier) {
  const unsigned int num_data = 6;
  const unsigned int num_input = 2;
  const unsigned int num_output = 3;
  fann_type inputs[num_data * num_input] = {0.0, 0.0, 0.1, 0.2, 1.0, 0.0,
                                            0.9, 0.1, 0.0, 1.0, 0.1, 0.9};
  fann_type outputs[num_data * num_output] = {1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1};
  TrainData data(fann_create_train_array(num_data, num_input, inputs, num_output, outputs),
                 &fann_destroy_train);
  ASSERT_NE(data, nullptr);
  Net ann = make_net(num_input, 6, num_output, FANN_SOFTMAX, 0.5, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);

  fann_train_on_data(ann.get(), data.get(), 1000, 0, 0.001f);

  EXPECT_EQ(fann_get_errno((struct fann_error *)ann.get()), FANN_E_NO_ERROR);
  EXPECT_LT(fann_test_data(ann.get(), data.get()), 0.001f);
  for (unsigned int i = 0; i < num_data; ++i) {
    fann_type *output = fann_run(ann.get(), data->input[i]);
    ASSERT_NE(output, nullptr) << "sample " << i;
    unsigned int predicted = 0;
    for (unsigned int j = 1; j < num_output; ++j) {
      if (output[j] > output[predicted]) {
        predicted = j;
      }
    }
    EXPECT_EQ(data->output[i][predicted], 1.0) << "sample " << i;
  }
}

TEST(FannTestSoftmax, SaveAndLoadPreserveSoftmaxAndCrossEntropy) {
  const char *path = "fann_test_softmax.net";
  Net ann = make_net(3, 4, 3, FANN_SOFTMAX, 0.8, FANN_ERRORFUNC_CROSS_ENTROPY);
  ASSERT_NE(ann, nullptr);
  fann_type input[3] = {0.2, 0.4, -0.6};
  fann_type *original = fann_run(ann.get(), input);
  ASSERT_NE(original, nullptr);
  // fann_run reuses its output buffer, so copy before the next call overwrites it.
  std::vector<fann_type> expected(original, original + fann_get_num_output(ann.get()));

  ASSERT_EQ(fann_save(ann.get(), path), 0);
  Net loaded(fann_create_from_file(path), &fann_destroy);
  EXPECT_EQ(std::remove(path), 0);
  ASSERT_NE(loaded, nullptr);

  EXPECT_EQ(fann_get_train_error_function(loaded.get()), FANN_ERRORFUNC_CROSS_ENTROPY);
  EXPECT_EQ(fann_get_activation_function(loaded.get(), 2, 0), FANN_SOFTMAX);
  const std::size_t loaded_outputs = fann_get_num_output(loaded.get());
  ASSERT_EQ(loaded_outputs, expected.size());
  fann_type *output = fann_run(loaded.get(), input);
  ASSERT_NE(output, nullptr);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(output[i], expected[i], 1e-9);
  }
}
