import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.optimize import curve_fit
from skneuromsi.neural import Paredes2025
from skneuromsi.sweep import ParameterSweep
from scipy.optimize import differential_evolution
from utils_common import CommonCauseProcessingStrategy
from tqdm import tqdm



import logging
import sys

log_file = "log.txt"

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='w'),
        logging.StreamHandler(sys.stdout)  
    ]
)



logging.info("Starting the script...")


neurotypical_df_raw = loadmat('./data/mat/td_exp4.mat')
columns = ['subject_id', 'delay', 'delay_abs', 'sign', 'prop_common_cause']
neurotypical_df = pd.DataFrame(neurotypical_df_raw['td'], columns=columns)


neurotypical_df_short = neurotypical_df

neurotypical_df_adj = neurotypical_df_short[['subject_id', "delay", "prop_common_cause"]]


grouped = neurotypical_df_adj.groupby("delay", as_index=False).agg({"prop_common_cause": "mean"})

grouped_short = grouped.iloc[::2]
zero_value = grouped.loc[grouped['delay']==0]

grouped_short = pd.concat((grouped_short, zero_value))

grouped_sorted = grouped_short.sort_values("delay")

grouped_sorted['visual_onset'] = 800.0


auditory_onset_values = grouped_sorted['visual_onset'] + grouped_sorted['delay']*1000
grouped_sorted['audio_onset'] = auditory_onset_values


grouped_sorted = grouped_sorted.loc[~grouped_sorted['delay'].isin([0.01, -0.01])]

audio_onsets_nt = grouped_sorted["audio_onset"].to_numpy()
empirical_p_common_nt = grouped_sorted["prop_common_cause"].to_numpy()



def common_cause_job(
    a_tau,
    v_tau,
    m_tau,
    cm_weight,
    fb_weight,
    ff_weight,
    cross_modal_latency,
    feed_latency,
    lateral_excitation,
    lateral_inhibition,

):


    # Build model
    model = Paredes2025(
        time_range=(0, 1700),
        neurons=30,
        position_range=(0, 30),
        s=0.7,
        theta=16.1,
        tau=(a_tau, v_tau, m_tau),
    )

    # Set up parameter sweep
    sp = ParameterSweep(
        model=model,
        target="auditory_onset",
        repeat=1,
        n_jobs=1,
        range=audio_onsets_nt,
        processing_strategy=CommonCauseProcessingStrategy(),
    )

    try:
        res = sp.run(
            auditory_soa=None,
            auditory_intensity=1.45,
            visual_intensity=1.2,
            auditory_stim_n=1,
            visual_stim_n=1,
            visual_onset=800.0,
            auditory_duration=50,
            visual_duration=50,
            lateral_excitation=lateral_excitation,
            lateral_inhibition=lateral_inhibition,
            cross_modal_weight=cm_weight,
            feedback_weight=fb_weight,
            feedforward_weight=ff_weight,
            cross_modal_latency=cross_modal_latency,
            feed_latency=feed_latency,
            causes_kind="prob",
            noise=True,
            noise_level = 0.5,
            visual_gain=0.78,
            auditory_gain=1.1,
            multisensory_gain=2.05,
            visual_sigma=10,
            lateral_excitation_sigma=8,
            lateral_inhibition_sigma=30,
        )
    except Exception as e:
        print("ERROR inside sp.run:", repr(e))
        raise

    return res



def causal_cost(theta):
    logging.info(f'Theta values: {theta}')
    model_data = common_cause_job(
        a_tau=theta[0],
        v_tau=theta[1],
        m_tau=theta[2],
        cm_weight=theta[3],
        fb_weight=theta[4],
        ff_weight=theta[5],
        cross_modal_latency = theta[6],
        feed_latency = theta[7], 
        lateral_excitation = theta[8],
        lateral_inhibition = theta[9]
    )
    

    model_data = np.asarray(model_data)
    exp_data = empirical_p_common_nt
    logging.info(f"Returned values: {model_data}")
    logging.info(f'Actual Data: {exp_data}')

    cost = np.sum(np.square(np.divide(model_data - exp_data, exp_data + 1e-6)))
    logging.info(f'Current Cost: {cost}')

    return cost





bounds = [
    (6, 20), (6.25, 60), (6, 120), (0.001, 0.05), (0.001, 1), (0.001, 15),  
    (16, 80),       
    (95, 160),     
    (0.8, 2.0),     
    (0.8, 2.0)      
]


if __name__ == '__main__':
    fit_result = differential_evolution(
        causal_cost,
        bounds,
        disp=True,
        updating="deferred",
        workers=-1,
        polish=True,
        maxiter = 20
    )

    best_params = fit_result.x
    best_loss = fit_result.fun

    output_str = (
        "===== Optimization Finished =====\n"
        f"Best parameters: {best_params}\n"
        f"Best loss: {best_loss}\n"
    )

    with open('best_params.txt', 'w') as f:
        f.write(output_str)

    logging.info(output_str)

