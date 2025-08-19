from skneuromsi.sweep import ProcessingStrategyABC
from scipy.signal import find_peaks
import itertools
import numpy as np


def calculate_two_peaks_probability(visual_peaks_values):
    combinations = list(
        itertools.chain.from_iterable(
            itertools.combinations(visual_peaks_values, i + 2)
            for i in range(len(visual_peaks_values))
        )
    )

    probs_array = np.array([], dtype=np.float16)

    for i in combinations:
        probs_array = np.append(probs_array, np.array(i).prod())

    return probs_array.sum() / probs_array.size



class CommonCauseProcessingStrategy(ProcessingStrategyABC):
    def map(self, result):
        max_pos = result.stats.dimmax().positions
        m_activity = (
            result.get_modes(include="multi")
            .query(f"positions=={max_pos}")
            .multi.values
        )

        if (m_activity > 0.05).any():
            
            peaks, properties = find_peaks(
                m_activity,
                height=0.05,
                prominence=0.05,
                distance=36/0.01
            )

            peak_heights = properties.get("peak_heights", [])

            if len(peaks) < 1:
                p_single_cause = 0
            elif len(peaks) == 1:
                p_single_cause = peak_heights[0]
            else:
                p_single_cause = 1 - calculate_two_peaks_probability(peak_heights)
        else:
            p_single_cause = 0

        return p_single_cause

    def reduce(self, results, **kwargs):
        return np.array(results, dtype=np.float16)


class CommonCauseProcessingStrategy_Explore(ProcessingStrategyABC):
    def map(self, result):
        
        max_pos = result.stats.dimmax().positions
        m_activity = (
            result.get_modes(include="multi")
            .query(f"positions=={max_pos}")
            .multi.values
        )
        

        if (m_activity > 0.05).any():
            
            peaks, properties = find_peaks(
                m_activity,
                height=0.05,
                prominence=0.05,
                distance=36/0.01
            )

            peak_heights = properties.get("peak_heights", [])
            print(peak_heights)
            if len(peaks) < 1:
                p_single_cause = 0
            elif len(peaks) == 1:
                p_single_cause = peak_heights[0]
            else:
                p_single_cause = 1 - calculate_two_peaks_probability(peak_heights)
        else:
            p_single_cause = 0

        return result, p_single_cause

    def reduce(self, results, **kwargs):
        results_list = [res[0] for res in results]
        experiment_result = [res[1] for res in results]
        

        return results_list, experiment_result