<h1 align="center"> 
Region-Disentangled Diffusion Model for High-Fidelity PPG-to-ECG Translation
</h1>

<h3 align="center">
AAAI 2024
</h3>
<h3 align="center">
<a href="https://www.debadityashome.com">Debaditya Shome</a>
&nbsp;
Pritam Sarkar
&nbsp;
Ali Etemad
</h3>

<h2 align="center">
My Contribution
</h2>
I took a preexisting model and performed different experiments on them. The folders ACC, LoRA, preprocessing, spectral_loss, visualisations and weighted_waveform_loss contains the edited files needed for each experiment. Replace the files in the main with these files to see the updates.

<h3 align="center">
ACC
</h3>
This experiment focused on incorporating accelerometer information into the model

<h3 align="center">
LoRA
</h3>
This experiment focused seeing if LoRA could be used for this model

<h3 align="center">
ACC
</h3>
This experiment focused on incorporating pulse transit time into the preprocessing

<h3 align="center">
Spectral Loss and Weighted Waveform Loss
</h3>
This experiment altering the loss function

<h3 align="center">
Visualisations
</h3>
This developed a user interface for the model





### Updates
- [x] Paper
- [x] RDDM algorithm
- [x] Training code
- [x] Pretrained diffusion weights (https://drive.google.com/drive/folders/1Z7JQ5VdTrekx4lbARJNIUiR5D-4Kz7wg?usp=sharing)
- [ ] CardioBench
- [x] Evaluation code

#### ** You may follow this repo to receive future updates. **


### Abstract
The high prevalence of cardiovascular diseases (CVDs) calls for accessible and cost-effective continuous cardiac monitoring tools. Despite Electrocardiography (ECG) being the gold standard, continuous monitoring remains a challenge, leading to the exploration of Photoplethysmography (PPG), a promising but more basic alternative available in consumer wearables. This notion has recently spurred interest in translating PPG to ECG signals. In this work, we introduce Region-Disentangled Diffusion Model (RDDM), a novel diffusion model designed to capture the complex temporal dynamics of ECG. Traditional Diffusion models like Denoising Diffusion Probabilistic Models (DDPM) face challenges in capturing such nuances due to the indiscriminate noise addition process across the entire signal. Our proposed RDDM overcomes such limitations by incorporating a novel forward process that selectively adds noise to specific regions of interest (ROI) such as QRS complex in ECG signals, and a reverse process that disentangles the denoising of ROI and non-ROI regions. Quantitative experiments demonstrate that RDDM can generate high-fidelity ECG from PPG in as few as 10 diffusion steps, making it highly effective and computationally efficient. Additionally, to rigorously validate the usefulness of the generated ECG signals, we introduce CardioBench, a comprehensive evaluation benchmark for a variety of cardiac-related tasks including heart rate and blood pressure estimation, stress classification, and the detection of atrial fibrillation and diabetes. Our thorough experiments show that RDDM achieves state-of-the-art performance on CardioBench. To the best of our knowledge, RDDM is the first diffusion model for cross-modal signal-to-signal translation in the bio-signal domain.


### Citation
If you find this repository useful, please consider giving a star :star: and citation using the given BibTeX entry:

```
@article{shome2023region,
  title={Region-Disentangled Diffusion Model for High-Fidelity PPG-to-ECG Translation},
  author={Shome, Debaditya and Sarkar, Pritam and Etemad, Ali},
  journal={arXiv preprint arXiv:2308.13568},
  year={2023}
}
```

### Acknowledgments
This work was supported by Mitacs, Vector Institute, and
Ingenuity Labs Research Institute.


### How to run this code
A conda environment with Python 3.11 needs to be installed, as well as torch with CUDA complied
The following Python libraries also needs to be installed
-torch
-wandb
-random
-tqdm
-warnings
-numpy
-neurokit2
-sklearn
-statistics
-functools
-typing
-math
-biosppy
-sys
-torchmetrics
-matplotlib
-scipy
-pandas

or alternatively do conda env create -f virtualenvironmentconda.yml - this contains all modules named in later readme files too

In train.py wandb.init needs to be changed to your wandb details
In data.py the DATA_PATH in get_datasets needs to be altered to where you have stored the databases

The following links can be used to get the databases
WESAD - https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html
CAPNO - https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/NLB8IT 
BIDMC - https://physionet.org/content/bidmc/1.0.0/
MIMIC - https://ppg-beats.readthedocs.io/en/latest/datasets/mimic_perform_af/ - download the CSV versoin
DALIA - https://archive.ics.uci.edu/dataset/495/ppg+dalia
The preprocessing algorithm expects the following file structure
../databases
--BIDMC
----bidmc_data.mat
--CAPNO
----x_8min_signal.csv
--DALIA
----Sx
------Sx.pkl
--MIMIC
----mimic_perform_af_x_data.csv
----mimic_perform_nonaf_x_data.csv
--WESAD
----Sx
------Sx.pkl



Preprocessing.py can be used to convert it from the format on the database to one that the model can process

Run getBIDMC(), getCAPNO(), getDALIA(), getMIMIC(), getWESAD() on a window size of 2

Run getDALIA(), getWESAD() on a window size of 4 + 8

Run train.py to get the model and std_eval.py to evaluate the model

To run std_eval.py you need rddm_conditon_encoder_1.pth and rddm_condition_encoder_2.pth and rddm_main_network.pth in checkpoints. You can do this by renaming the files produced by train.py.