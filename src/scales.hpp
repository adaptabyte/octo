// scales.hpp - powers of two that bring the sublayers' inputs into FP16's range: the largest value seen (always the first token's, whose activations are
// up to ten thousand times the others') lands between 8192 and 16384, a quarter of the format's limit.  From tools/ref_forward.py --stats.
#pragma once
namespace octo {
constexpr int kScaleA[40] = {15, 15, 12, 14, 13, 14, 13, 13, 10, 10, 11, 9, 9, 8, 12, 13, 10, 10, 9, 7, 6, 6, 5, 4, 3, 4, 4, 2, 4, 0, 0, 1, 0, 2, 1, 1, 3, 6, 0, 4};      // attention input times the norm's weight
constexpr int kScaleF[40] = {15, 14, 11, 12, 11, 11, 12, 9, 12, 8, 8, 6, 7, 8, 6, 3, 5, 5, 4, 3, 2, 0, -1, 0, -2, -2, -2, 0, -2, -3, -2, -3, -2, -1, 0, -2, -3, -3, -1, -1};      // the experts' input
constexpr int kScaleD = 4, kScaleDH = 4;      // the drafter's inputs: no first token there
constexpr int kScaleH = -1, kScaleG = 12;      // the head's input; the n-gram tables' values
}  // namespace octo
