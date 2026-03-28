Replace/add this files to the main folder and then
To run the code 
in checkpoints the following files need to exist
rddm_main_network.pth
rddm_condition_encoder_1.pth
rddm_condition_encoder_2.pth

In the conda environment the following modules need to be downloaded, in addition to ones mentioned in the main readme file
-Subprocess
-ploty.graph_graph
-Streamlit

To run the code
Activate the conda environment
Run export MKL_THREADING_LAYER=GNU if necessary
Run streamlit run visualisations.py