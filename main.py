import pandas as pd
import os
from tqdm import tqdm
from util import extract_features

DATA_PATH = os.path.join(".", "data")

OXFORD_PARKINSONS_PATH = os.path.join(DATA_PATH, "oxford_parkinsons", "parkinsons_classification_data.csv")

PRIOR_ET_AL_PATH = os.path.join(DATA_PATH, "prior_et_al")
PRIOR_ET_AL_DEMOGRAPHICS = os.path.join(PRIOR_ET_AL_PATH, "Demographics_age_sex.xlsx")
PRIOR_ET_AL_HEALTHY_WAV_PATH = os.path.join(PRIOR_ET_AL_PATH, "HC_AH")
PRIOR_ET_AL_PD_WAV_PATH = os.path.join(PRIOR_ET_AL_PATH, "PD_AH")

OXFORD_PARKINSONS_DF = pd.read_csv(OXFORD_PARKINSONS_PATH)

PRIOR_ET_AL_DEMOGRAPHICS_DF = pd.read_excel(PRIOR_ET_AL_DEMOGRAPHICS)
HEALTHY_WAV_FILES = [f for f in os.listdir(PRIOR_ET_AL_HEALTHY_WAV_PATH) if f.endswith(".wav")]
PD_WAV_FILES = [f for f in os.listdir(PRIOR_ET_AL_PD_WAV_PATH) if f.endswith(".wav")]

healthy_features_list = []

for wav_file in tqdm(HEALTHY_WAV_FILES, desc="Processing healthy .wav files from Prior et. al."):
    file_path = os.path.join(PRIOR_ET_AL_HEALTHY_WAV_PATH, wav_file)
    features = extract_features(file_path)
    # Adapt to new output format: dict with 'keys' and 'values'
    if isinstance(features, dict) and 'keys' in features and 'values' in features:
        healthy_features_list.append(dict(zip(features['keys'], features['values'])))
    else:
        healthy_features_list.append(features)

HEALTHY_DF = pd.DataFrame(healthy_features_list)
HEALTHY_DF["status"] = 0

pd_features_list = []

for wav_file in tqdm(PD_WAV_FILES, desc="Processing PD .wav files from Prior et. al."):
    file_path = os.path.join(PRIOR_ET_AL_PD_WAV_PATH, wav_file)
    features = extract_features(file_path)
    # Adapt to new output format: dict with 'keys' and 'values'
    if isinstance(features, dict) and 'keys' in features and 'values' in features:
        pd_features_list.append(dict(zip(features['keys'], features['values'])))
    else:
        pd_features_list.append(features)

PD_DF = pd.DataFrame(pd_features_list)
PD_DF["status"] = 1

PRIOR_ET_AL_DF = pd.concat([HEALTHY_DF, PD_DF], ignore_index=True)

PRIOR_ET_AL_DF.to_csv(os.path.join(PRIOR_ET_AL_PATH, "parkinsons_data.csv"), index=False)

pd.concat([PRIOR_ET_AL_DF, OXFORD_PARKINSONS_DF], ignore_index=True).to_csv("combined_dataset.csv", index=False)