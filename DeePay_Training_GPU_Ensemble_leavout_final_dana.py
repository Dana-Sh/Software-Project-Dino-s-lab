#Load Libraries
#check env
import sys
import os

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Conda environment:", os.environ.get("CONDA_DEFAULT_ENV"))

import os
import random
import numpy as np
import tensorflow as tf
# from tensorflow.keras.models import Model, load_model
# from tensorflow.keras.layers import Dense, Activation, Permute, Dropout, multiply
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, AveragePooling2D
# from tensorflow.keras.layers import SeparableConv2D, DepthwiseConv2D, SpatialDropout2D
# from tensorflow.keras.layers import BatchNormalization, TimeDistributed
# from tensorflow.keras.layers import Input, Flatten
# from tensorflow.keras.regularizers import l1_l2
# from tensorflow.keras.constraints import max_norm
# from tensorflow.keras import backend as K
# from tensorflow.keras import optimizers
# from tensorflow.keras.utils import plot_model
from tensorflow.keras import optimizers
import scipy.io
import h5py
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate
import pandas as pd
from importlib import reload
from aux_funcs import *
import gc
#from tcn import TCN
from tensorflow.python.client import device_lib
print("tensorflow Imported from:", tf.__file__)


# Set pseudo-random generator at a fixed value
seed_value= 1
os.environ['PYTHONHASHSEED']=str(seed_value)
random.seed(seed_value)
np.random.seed(seed_value)
tf.random.set_seed(seed_value)


#Define working directory
os.chdir('C:\\Users\\Beast\\Dropbox\\LabDropbox\\Adam_2\\DL-EEG\\Data_Analysis\\Network\\')
###Paths
print(os.getcwd())
path_161=os.getcwd()+'\\Inbal\\CNN-LSTM\\'
print(path_161)

#Clear Memory
model = None
gc.collect()


### GPU Run definitions
# Define distibuted computing strategy
# Limit TensorFlow to just one GPU
#SWITCH HERE BETWEEN 0 AND 1 FOR PARALLEL RUNS
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# Check available devices
print(device_lib.list_local_devices())
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
print("Available GPUs:", len(gpus))
# Enable distribution strategy
#WE HIDE THE SECOND GPU FROM TENSORFLOW SO THI IS ALLWAYS 0
strategy = tf.distribute.OneDeviceStrategy(device="/gpu:0")


###Training Configurations and parameters

ITI=0 # 0 or 1. If 0, takes out 1 second ITI data. if 1, includes ITI
time_to_include='range' #'range' or 'all'
#time_start_vec=[0,3,0,2,4,0,1,2,3,4,5,0,0,1,0,1,2]; #option for choosing the second to start from
#time_end_vec=[3,6,2,4,6,1,2,3,4,5,6,6,5,6,4,5,6]; #option for choosing the second to end
                # Missing: 1,4 ; 2,5 ; 1,3 ; 3,5 - Change name of Results Excel!!! So it won't delete the existing one
time_start_vec=[1,2,1,3]
time_end_vec=[4,5,3,5]
median_shift=0 # option to shift the median in order to balance data and to catch a 3 answer as low value
SF=250 # Sampling frequency. For inbal: 500//2

#choose electrodes
elec_choose=[0,1,2,3,4,5,6,7] #For fit to glassview Take only F7,Fp1,Fp2, F8 electrodes Original order: Electrodes={'F7', 'FP1', 'FPZ' 'FP2', 'F8', 'FZ', 'CZ', 'PZ'}

###Network training parameters
xtype='Ad'# BDM, Ad
ytype='_lable'# _1 - BDM same day ,_2 - BDM after 1 week ,label - for Ads how much willing to pay,liking - for Ads how much they liked the Ad
epochs=6000
ensemble_num=2
patience=60

##Define Size of leavout +iterations
#For train_test_split
#For cross-validation manual leavout
#Total number of items: 26, total number of subs: 161
#Now before train-test split in each case


#Choose extreme values for training
Y_ext_values=[0.35,0.65]
print('Y_ext_values')
print(Y_ext_values)
extY_val = str(Y_ext_values[0]) + '_' + str(Y_ext_values[1])  # naming for saving files

#more training params
lr= 0.001 # This is changable according to HP tuning, where there was HP tuning
beta_1=0.9
beta_2=0.999
decay=0.0
batch_size=128
batch_size_predict=600
save_training_weights='yes' #'yes' or 'no'
#loss and metrics
reg_loss = 'mse'
reg_metrics=['mae','mse']
class_loss = 'categorical_crossentropy'
class_metrics=['accuracy']


#Choose Models to run
#All models In my article:
#EEG_ATCNet currently not working, needs more updated version of tf, at least tf 2.4
#model_name_vec=['DeePay_TCN', 'Musallam_et_al', 'EEG_TCNet', 'EEGNet', 'DeepConvNet', 'DeePay_TCN_Shuffled']
#Additional models in adams article I am currently not using:
#model_name_vec=['Amin_et_al', 'Khare_et_al', 'Zhang_et_al' 'DeePay', 'DeePay_final']

model_name_vec=['DeePay_TCN','DeePay_TCN_Shuffled']
#Choose type of prediction, can be both
modeltype_vec=['Classification', 'Regression'] # Classification, Regression


#Choose cases to run. Options: 1. ingroupinproduct 2. ingroupuotproduct 3. outproductingroup 4. outproductoutgroup
case_vec=[1]

for case in case_vec:

    ###Load and process base data
    datatype = xtype + ytype
    ##Load Data
    f = h5py.File(path_161 + 'XData' + datatype + '.mat', 'r')
    print(path_161 + 'XData' + datatype + '.mat')
    X = f['XData' + datatype][()]
    X = X.T
    Y = scipy.io.loadmat(path_161 + 'YData' + datatype + '.mat')
    print(path_161 + 'YData' + datatype + '.mat')
    Y = Y['YData' + datatype]
    print('YData' + datatype)
    print(Y.shape)

    # Here insert time window cutting.
    n, en, tn = X.shape
    print(X.shape)
    print(en)
    X = X.reshape(n, en, tn, 1)
    print(X.shape)

    #Save original X and Y and make index vector of all data
    Y_orig=Y.copy()
    X_orig=X.copy()
    idx_orig = np.arange(0, Y_orig.shape[0]).reshape(-1, 1)
    ## Keep Extremes - For Classification also change Y to categorical. for regression keep real values
    extY = (Y_orig <= np.quantile(Y_orig, Y_ext_values[0])) | (Y_orig >= np.quantile(Y_orig, Y_ext_values[1]))
    print(Y_ext_values[0])
    print(extY.shape)
    bo = extY == 1
    print(bo.shape)

    ## Keep realY for regression, make categorical Y for classification
    real_Y = Y_orig.copy()
    Y_cat_orig = Y_orig >= (np.median(Y_orig) + median_shift)  # This line defines 1 as the high label
    Y_cat_orig = to_categorical(Y_cat_orig)

    ## Define boolean X,Y for training 35-50%, 50-65%
    X_50_orig = X_orig[~bo.flatten(), :, :]
    Y_50_orig = Y_cat_orig[~bo.flatten()]
    real_Y_50_orig = real_Y[~bo.flatten()]
    idx_50_orig = idx_orig[~bo.flatten()]
    print(X_50_orig.shape)
    print(Y_50_orig.shape)
    ## Define X,Y for training 0-35%, 65-100%
    Y = Y_cat_orig[bo.flatten(), :]
    X = X_orig[bo.flatten(), :, :]
    real_Y_ext = real_Y[bo.flatten(), :]
    idx_ext = idx_orig[bo.flatten(),:]
    print(Y.shape)
    print(X.shape)
    n, en, tn, ch = X.shape

    #Before test split, from all
    inds_20_80 = np.logical_or(real_Y <= np.quantile(real_Y, 0.2),
                               real_Y >= np.quantile(real_Y, 0.8)).flatten()

    Y20_80_before_test_split = Y_cat_orig[inds_20_80]
    X20_80_before_test_split = X_orig[inds_20_80, :, :]
    real_Y20_80_before_test_split = real_Y[inds_20_80]
    idx20_80_before_test_split = idx_orig[inds_20_80]

    inds_35_65 = np.logical_and(np.logical_or(real_Y <= np.quantile(real_Y, 0.35),
                                              real_Y >= np.quantile(real_Y, 0.65)).flatten(),
                                ~inds_20_80)
    Y35_65_before_test_split = Y_cat_orig[inds_35_65]
    X35_65_before_test_split = X_orig[inds_35_65, :, :]
    real_Y35_65_before_test_split = real_Y[inds_35_65]
    idx35_65_before_test_split = idx_orig[inds_35_65]


    #Plot Histograms of data before splitting
    ##Figure paths
    current_run_folder = 'Dana_June_2025'
    figure_path = os.getcwd() + '\\Inbal\\Figures\\' + current_run_folder + '\\' + datatype + '\\'
    os.makedirs(figure_path, exist_ok=True)

    # Plot Histograms of labels
    # Create a figure with 6 subplots
    fig, axes = plt.subplots(2, 5, figsize=(30, 20))

    # Define data and titles
    data_labels = [real_Y, real_Y_ext, real_Y_50_orig, Y_cat_orig, Y, Y_50_orig,
                   Y20_80_before_test_split, real_Y20_80_before_test_split,
                   Y35_65_before_test_split, real_Y35_65_before_test_split
                   ]
    titles = ["Full Real Y", "real_Y35_65 for training", "real_Y_50", "Full Categorical Y", "Y35_65 for training",
              "Y_50",
              "Y20_80_before_test_split", "real_Y20_80_before_test_split",
              "Y35_65_before_test_split", "real_Y35_65_before_test_split"
              ]

    # Plot histograms
    for ax, d, title in zip(axes.flatten(), data_labels, titles):
        ax.hist(d)
        ax.set_title(title)

    # Adjust layout
    plt.tight_layout()

    # Save the figure
    plt.savefig(figure_path + 'label_before_test_split_histograms.png')
    plt.close()

    ###SPLIT TRAIN, TEST, VALID
    # Initialize dataframe for saving results to excel
    all_results = pd.DataFrame()
    all_results_stds = pd.DataFrame()

    #Initialize Dictionary for saving train,test, valid data
    #Here indexes of partitions will be saved for each iteration, the splits themselves will be done in the training loop to save memory
    split_data_dict = {}
    if case == 1:
        #Define leavout percentage
        #10%:
        #test_valid_percent = 0.1
        #item_leavout = 3
        #subject_leavout = 18
        #iter_num = 9
        #15%:
        test_valid_percent = 0.15
        item_leavout = 4
        subject_leavout = 23
        iter_num = 1
        #Here no need for idx dictionary because there are no iterations
        #Set figure path for case
        split_mode = 'ingroup'; split_mode_product = 'inproduct'
        figure_path_case = figure_path + split_mode + split_mode_product + '_split_per_'+str(test_valid_percent)+ '\\'
        os.makedirs(figure_path_case, exist_ok=True)
        ## Split Train data to Train and Validation
        X_train, X_test, Y_train, Y_test, idx_train, idx_test, real_Y_train, real_Y_test = train_test_split(
            X, Y, idx_ext, real_Y_ext, test_size=test_valid_percent, random_state=seed_value, shuffle=True)
        print(X_train.shape, X_test.shape, Y_train.shape, Y_test.shape)
        print('idx_ext, idx_train, idx_test')
        print(idx_ext.shape, idx_train.shape, idx_test.shape)
        print('Positive Training: ' + str(Y_train[:, 0].sum()) + '/' + str(len(Y_train)) +
              '. Positive Test:' + str(Y_test[:, 0].sum()) + '/' + str(len(Y_test)))
        # Split test set to 35_65 and 20_80 according to original arrays. Y_50 remains the same because anyway not in train
        Y20_80 = Y_cat_orig[np.intersect1d(idx_test, idx20_80_before_test_split)]
        X20_80 = X_orig[np.intersect1d(idx_test, idx20_80_before_test_split), :, :]
        real_Y20_80 = real_Y[np.intersect1d(idx_test, idx20_80_before_test_split)]

        Y35_65 = Y_cat_orig[np.intersect1d(idx_test, idx35_65_before_test_split)]
        X35_65 = X_orig[np.intersect1d(idx_test, idx35_65_before_test_split), :, :]
        real_Y35_65 = real_Y[np.intersect1d(idx_test, idx35_65_before_test_split)]

        X_50 = X_50_orig
        Y_50 = Y_50_orig
        real_Y_50 = real_Y_50_orig

        # Split into training and validation:
        X_train, X_valid, Y_train, Y_valid, idx_train, idx_valid, real_Y_train, real_Y_valid = train_test_split(
            X_train, Y_train, idx_train, real_Y_train, test_size=test_valid_percent, random_state=seed_value,
            shuffle=True)
        print('Positive Training: ' + str(Y_train[:, 0].sum()) + '/' + str(len(Y_train)) +
              '. Positive Valid:' + str(Y_valid[:, 0].sum()) + '/' + str(len(Y_valid)))
        print(X_train.shape, X_valid.shape, Y_train.shape, Y_valid.shape)
        print('idx_train, idx__valid')
        print(idx_train.shape, idx_valid.shape)

        # Plot Histograms of labels
        # Create a figure with 6 subplots
        fig, axes = plt.subplots(2, 5, figsize=(30, 20))

        # Define data and titles
        data_labels = [Y_train, real_Y_train,
                       Y_valid, real_Y_valid,
                       Y_test, real_Y_test,
                       Y_50, real_Y_50,
                       Y20_80, real_Y20_80,
                       Y35_65, real_Y35_65
                       ]
        titles = ["Y_train", "real_Y_train",
                  "Y_valid", "real_Y_valid",
                  "Y_test_full", "real_Y_test_full",
                  "Y_50_test", "real_Y_50_test",
                  "Y20_80_test", "real_Y20_80_test",
                  "Y35_65_test", "real_Y35_65_test"
                  ]

        # Plot histograms
        for ax, d, title in zip(axes.flatten(), data_labels, titles):
            ax.hist(d)
            ax.set_title(title)

        # Adjust layout
        plt.tight_layout()

        # Save the figure
        plt.savefig(figure_path_case + 'label_after_test_split_histograms.png')
        plt.close()

    # Delete unused variables to save memory
    del X_orig, Y_orig, Y_cat_orig, real_Y
    #Save original variables before slicing by time
    X_train_all_times = X_train.copy()
    X_valid_all_times = X_valid.copy()
    X_test_all_times = X_test.copy()
    X20_80_all_times = X20_80.copy()
    X35_65_all_times = X35_65.copy()
    X_50_all_times = X_50.copy()

        ## TRAINING LOOP PER MODEL NAME
    for time in range((len(time_start_vec))):
        time_start = time_start_vec[time]
        time_end = time_end_vec[time]
        print(time_start, "and", time_end)
        figure_path_case_time = figure_path_case + 'start' + str(time_start) + '_end' +str(time_end)
        if time_to_include == 'all':
            if ITI == 0:
                X_train = X_train_all_times[:, elec_choose, 1 * SF:]
                X_valid = X_valid_all_times[:, elec_choose, 1 * SF:]
                X_test = X_test_all_times[:, elec_choose, 1 * SF:]
                X20_80 = X20_80_all_times[:, elec_choose, 1 * SF:]
                X35_65 = X35_65_all_times[:, elec_choose, 1 * SF:]
                X_50 = X_50_all_times[:, elec_choose, 1 * SF:]
                print ('AAAAAAAAAAAAAAAA')
                print('X_train shape after range cutting')
                print(X_train.shape)
            else:
                X_train = X_train_all_times[:, elec_choose, :]
                X_valid = X_valid_all_times[:, elec_choose, :]
                X_test = X_test_all_times[:, elec_choose, :]
                X20_80 = X20_80_all_times[:, elec_choose, :]
                X35_65 = X35_65_all_times[:, elec_choose, :]
                X_50 = X_50_all_times[:, elec_choose, :]
                print ('AAAAAAAAAAAAAAAA')
                print('X_train shape after range cutting')
                print(X_train.shape)
        elif time_to_include == 'range':
            if ITI == 0:
                X_train = X_train_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                X_valid = X_valid_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                X_test = X_test_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                X20_80 = X20_80_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                X35_65 = X35_65_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                X_50 = X_50_all_times[:, elec_choose, 1 * SF + time_start * SF: (1 + time_end) * SF]
                print ('AAAAAAAAAAAAAAAA')
                print('X_train shape after range cutting')
                print(X_train.shape)
            else:
                X_train = X_train_all_times[:, elec_choose, time_start * SF:time_end * SF]
                X_valid = X_valid_all_times[:, elec_choose, time_start * SF:time_end * SF]
                X_test = X_test_all_times[:, elec_choose, time_start * SF:time_end * SF]
                X20_80 = X20_80_all_times[:, elec_choose, time_start * SF:time_end * SF]
                X35_65 = X35_65_all_times[:, elec_choose, time_start * SF:time_end * SF]
                X_50 = X_50_all_times[:, elec_choose, time_start * SF:time_end * SF]
                print ('AAAAAAAAAAAAAAAA')
                print('X_train shape after range cutting')
                print(X_train.shape)
        #Redefine new size of X for model definition:
        n_train, en, tn, ch = X_train.shape
        for model_name in model_name_vec:
            print('Model Name');print(model_name)
            figure_path_model = figure_path_case_time + model_name + '_' + '_epochs_' + str(epochs) + '\\'
            os.makedirs(figure_path_model, exist_ok=True)

            # Initialize empty result variables
            acc_20_80_vec = []; auc_20_80_vec = []; f1_20_80_vec = []; rmse_20_80_vec = []
            acc_35_65_vec = []; auc_35_65_vec = []; f1_35_65_vec = []; rmse_35_65_vec = []
            acc_50_vec = []; auc_50_vec = []; f1_50_vec = []; rmse_50_vec = []
            acc_test_vec = []; auc_test_vec = []; f1_test_vec = []; rmse_test_vec = []
            #Loop through iterations:
            #If ingroup inproduct use data that is already splitted before and saved in variables, and do only one iteration
            #If cross-validation split here through indeces already computed and do all itrations
            for iter in range(iter_num):
                print('Training: ITERATION NUMBER')
                print(iter)
                if split_mode == 'ingroup' and split_mode_product == 'inproduct':
                    #No need to split data - already done
                    if iter > 0: print('Skipped iteration training- ingroupinproduct'); continue

                # Shuffle Y training labels if needed
                if '_Shuffled' in model_name:
                    np.random.shuffle(real_Y_train)  # Shuffle in place
                    np.random.shuffle(Y_train)  # Shuffle in place
                    np.random.shuffle(real_Y_valid)  # Shuffle in place
                    np.random.shuffle(Y_valid)  # Shuffle in place

                for modeltype in modeltype_vec:
                    ###Create model name specified by parameters chosen
                    # Create model name according to given parameters
                    if modeltype == 'Classification':
                        model_num = model_name + '_' + modeltype + '_' + datatype + '_' + split_mode + split_mode_product + '_split_per_'+str(test_valid_percent)+'_epochs_' + str(epochs) + '_extY_val_' + extY_val + '_ITI_' + str(ITI) + 'start' + str(time_start) +'end' + str(time_end) # this degfines the name of the current run to save
                    elif modeltype == 'Regression':
                        model_num = model_name + '_' + modeltype + '_' + datatype + '_' + split_mode + split_mode_product + '_split_per_'+str(test_valid_percent)+'_epochs_' + str(epochs) + '_ITI_' + str(ITI) + 'start' + str(time_start) +'end' + str(time_end) # this degfines the name of the current run to save

                    print('AAAAAAAAAAAAAAAA')
                    print('model_num')
                    print(model_num)
                    ###Load best hyperparameters.
                    # Currently ran HP tuning only for DeePay_TCN and Classification!
                    ## For others using what Adam defined
                    import json

                    # Load JSON configuration
                    if model_name in ['DeePay_TCN', 'DeePay', 'DeePay_final', 'DeePay_TCN_Shuffled', 'DeePay_Shuffled',
                                      'DeePay_final_Shuffled']:
                        if '_Shuffled' in model_name:
                            model_name_clean = model_name.replace('_Shuffled', '')
                        else:
                            model_name_clean = model_name

                        hp_path = os.getcwd() + '\\' + 'HP_tuning_130' + '\\'
                        with open(
                                hp_path + 'best_hparams' + datatype + '_' + model_name_clean + '_Classification' + '.json',
                                'r') as file:
                            config = json.load(file)

                    # Extract values from the JSON, applying defaults where needed - different set of parameters for different models!
                    if model_name in ['DeePay_TCN', 'DeePay_TCN_Shuffled']:
                        dropoutRate = config.get('dropoutRate', 0.2269)
                        SincFilters = config.get('SincFilters', 56)
                        kernLength = config.get('kernLength', 249)
                        DC_Filters = config.get('DC_Filters', 5)
                        AP1_KernelSize = tuple(map(int, config.get('AP1_KernelSize', '(1, 3)').strip('()').split(', ')))
                        AP2_KernelSize = tuple(map(int, config.get('AP2_KernelSize', '(1, 5)').strip('()').split(', ')))
                        Summation_Filters = config.get('Summation_Filters', 78)
                        SC_KernelSize = tuple(map(int, config.get('SC_KernelSize', '(1, 4)').strip('()').split(', ')))
                        bilstm_units = config.get('bilstm_units', 81)
                        # BL_DropRates = config.get('BL_DropRates', 0.242) Not for DeePay_TCN
                        norm_rate = config.get('norm_rate', 1)
                        LR_Alpha = config.get('LR_Alpha', 0.1)
                        lr = config.get('lr', 0.001)
                        Sampling_Rate = SF
                    elif model_name in ['DeePay', 'DeePay_Shuffled']:
                        dropoutRate = config.get('dropoutRate', 0.2269)
                        SincFilters = config.get('SincFilters', 56)
                        kernLength = config.get('kernLength', 249)
                        DC_Filters = config.get('DC_Filters', 5)
                        AP1_KernelSize = tuple(map(int, config.get('AP1_KernelSize', '(1, 3)').strip('()').split(', ')))
                        AP2_KernelSize = tuple(map(int, config.get('AP2_KernelSize', '(1, 5)').strip('()').split(', ')))
                        Summation_Filters = config.get('Summation_Filters', 78)
                        SC_KernelSize = tuple(map(int, config.get('SC_KernelSize', '(1, 4)').strip('()').split(', ')))
                        bilstm_units = config.get('bilstm_units', 81)
                        BL_DropRates = config.get('BL_DropRates', 0.242)
                        norm_rate = config.get('norm_rate', 1)
                        LR_Alpha = config.get('LR_Alpha', 0.1)
                        lr = config.get('lr', 0.001)
                        Sampling_Rate = SF
                    elif model_name in ['DeePay_final', 'DeePay_final_Shuffled']:
                        dropoutRate = config.get('dropoutRate', 0.4)
                        SincFilters = config.get('SincFilters', 56)
                        kernLength = config.get('kernLength', 249)
                        DC_Filters = config.get('DC_Filters', 5)
                        AP1_KernelSize = tuple(map(int, config.get('AP1_KernelSize', '(1, 3)').strip('()').split(', ')))
                        AP2_KernelSize = tuple(map(int, config.get('AP2_KernelSize', '(1, 5)').strip('()').split(', ')))
                        Summation_Filters = config.get('Summation_Filters', 78)
                        SC_KernelSize = tuple(map(int, config.get('SC_KernelSize', '(1, 4)').strip('()').split(', ')))
                        bilstm_units = config.get('bilstm_units', 80)
                        BL_DropRates = config.get('BL_DropRates', 0.242)
                        norm_rate = config.get('norm_rate', 1)
                        LR_Alpha = config.get('LR_Alpha', 0.104)
                        lr = config.get('lr', 0.001)
                        Sampling_Rate = SF

                    # Load Model funcs:
                    from tensorflow.keras.models import Model, load_model
                    from sincnet import SincConv2D
                    from tensorflow.keras.backend import squeeze
                    from tensorflow.keras.layers import LeakyReLU
                    from tensorflow.keras.layers import SeparableConv2D
                    from tensorflow.keras.layers import DepthwiseConv2D
                    from tcn import TCN

                    ##START TRAINING LOOP
                    ## Ensemble models
                    for i in range(1, ensemble_num):
                        print(f"seed Ensemble: {i}")

                        print('X_train size, X_valid, X_test')
                        print(X_train.size, X_valid.size, X_test.size)

                        # # Seed value
                        seed_ensemble_value = i

                        # # 1. Set `PYTHONHASHSEED` environment variable at a fixed value
                        os.environ['PYTHONHASHSEED'] = str(seed_ensemble_value)

                        # 2. Set `python` built-in pseudo-random generator at a fixed value
                        random.seed(seed_ensemble_value)

                        # 3. Set `numpy` pseudo-random generator at a fixed value
                        np.random.seed(seed_ensemble_value)

                        # # 4. Set `tensorflow` pseudo-random generator at a fixed value
                        tf.random.set_seed(seed_ensemble_value)

                        ##DEFINE MODEL - defining seperatly for each ensemble run to prevent wieght/internal state leakage
                        ### ADD HERE THE REST OF THE MODELS
                        ##With GPUs Strategy
                        # Model Options: DeePay_TCN, DeePay_final, DeePay,
                        with strategy.scope():
                            # opt=optimizers.legacy.Adam(lr=lr, beta_1=beta_1, beta_2=beta_2, epsilon=None, decay=decay, amsgrad=False)
                            #opt = optimizers.Adam(lr=lr, beta_1=beta_1, beta_2=beta_2, epsilon=None, decay=decay,amsgrad=False) #tf_updated_gpu
                            opt = optimizers.Adam(learning_rate=lr, beta_1=beta_1, beta_2=beta_2, epsilon=None, decay=decay,amsgrad=False) #tf_cuda162


                            # Load Chosen Model Architecture andcompile model with hyperparameters according to its build
                            if model_name in ['DeePay_TCN', 'DeePay_TCN_Shuffled']:
                                #import DeePay #Daniel
                                import DeePay_Reshape

                                #reload(DeePay) #Daniel
                                reload(DeePay_Reshape)

                                #DeePay = DeePay.DeePay_TCN  #Daniel
                                DeePay = DeePay_Reshape.DeePay_TCN
                                # Compile Model
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)
                                elif modeltype == 'Classification':  # No BL_Droprates. this is not relevant for DeePay_TCN
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)

                            elif model_name in ['DeePay', 'DeePay_Shuffled']:
                                import DeePay

                                reload(DeePay)
                                DeePay = DeePay.DeePay
                                # Compile Model
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   BL_DropRates=BL_DropRates, norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   BL_DropRates=BL_DropRates, norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)
                            elif model_name in ['DeePay_final', 'DeePay_final_Shuffled']:
                                #import DeePay #Daniel
                                import DeePay_Reshape

                                #reload(DeePay) #Daniel
                                reload(DeePay_Reshape)

                                #DeePay = DeePay.DeePay_final  #Daniel
                                DeePay = DeePay_Reshape.DeePay_final

                                # Compile Model
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   BL_DropRates=BL_DropRates, norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn, dropoutRate=dropoutRate,
                                                   Sampling_Rate=Sampling_Rate,
                                                   SincFilters=SincFilters, kernLength=kernLength,
                                                   DC_Filters=DC_Filters, AP1_KernelSize=AP1_KernelSize,
                                                   Summation_Filters=Summation_Filters, SC_KernelSize=SC_KernelSize,
                                                   AP2_KernelSize=AP2_KernelSize, bilstm_units=bilstm_units,
                                                   BL_DropRates=BL_DropRates, norm_rate=norm_rate,
                                                   LR_Alpha=LR_Alpha)

                            # Not Working, need tensorflow of 2.4 or higher, GPU env has tf 2.2
                            elif model_name == 'EEG_ATCNet':
                                from EEG_Archs.Altaheri_Models import ATCNet_
                                from EEG_Archs.attention_models import attention_block

                                DeePay = ATCNet_
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, n_classes=1, in_chans=en, in_samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, n_classes=2, Chans=en, Samples=tn)


                            # All Working with tf 2.2:
                            elif model_name == 'Musallam_et_al':
                                from EEG_Archs.Altaheri_Models import TCNet_Fusion

                                DeePay = TCNet_Fusion
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, n_classes=1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, n_classes=2, Chans=en, Samples=tn)

                            elif model_name == 'EEG_TCNet':
                                from EEG_Archs.Altaheri_Models import EEGTCNet

                                DeePay = EEGTCNet
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, n_classes=1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, n_classes=2, Chans=en, Samples=tn)

                            elif model_name == 'EEGNet':
                                from EEG_Archs.Altaheri_Models import EEGNet_classifier

                                DeePay = EEGNet_classifier
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, n_classes=1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, n_classes=2, Chans=en, Samples=tn)

                            elif model_name == 'DeepConvNet':
                                from EEG_Archs.Altaheri_Models import DeepConvNet

                                DeePay = DeepConvNet
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, nb_classes=1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, nb_classes=2, Chans=en, Samples=tn)

                            elif model_name == 'ShallowConvNet':
                                from EEG_Archs.Altaheri_Models import ShallowConvNet

                                DeePay = ShallowConvNet
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, nb_classes=1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, nb_classes=2, Chans=en, Samples=tn)


                            # Currently Unused, I have newer networks. These were used in Adam's article:
                            elif model_name == 'Khare_et_al':
                                from EEG_Archs.Khare_et_al import Khare

                                DeePay = Khare
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn)

                            elif model_name == 'Amin_et_al':
                                from EEG_Archs.fusion import Fusion

                                DeePay = Fusion
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn)

                            elif model_name == 'Zhang_et_al':
                                from EEG_Archs.Zhang_et_al import Zhang

                                DeePay = Zhang
                                if modeltype == 'Regression':
                                    model = DeePay(modeltype, 1, Chans=en, Samples=tn)
                                elif modeltype == 'Classification':
                                    model = DeePay(modeltype, 2, Chans=en, Samples=tn)

                        # Print model architecture
                        model.summary()
                        if model_name == 'DeePay_TCN':
                            from tcn import tcn_full_summary

                            tcn_full_summary(model)

                        print("Start training")

                        # Fit Model
                        from tensorflow.keras import callbacks

                        # Currently the callback being used for classification is the second one- accuracy. The loading of the best model uses the one with "final" in the filename
                        if modeltype == 'Classification':
                            earlyStopping = callbacks.EarlyStopping(monitor='val_accuracy', patience=patience, verbose=0,
                                                                    mode='max',
                                                                    restore_best_weights=True)
                            mcp_save = callbacks.ModelCheckpoint(
                                f'EnsembleModels/{i}_modelacc_iter_{iter}' + model_num + '.h5', verbose=1,
                                save_best_only=True, monitor='val_accuracy', mode='max')

                            print(f'EnsembleModels/{i}_modelacc_iter_{iter}' + model_num + '.h5')
                            print('X,Y shapes')
                            print(X_train.shape, Y_train.shape, X_valid.shape, Y_valid.shape, real_Y_valid.shape)
                            # Compile model in each ensemble run:
                            model.compile(loss=class_loss, optimizer=opt, metrics=class_metrics)
                            history = model.fit(X_train, Y_train, validation_data=(X_valid, Y_valid),
                                                batch_size=batch_size, epochs=epochs, verbose=2, shuffle=True,
                                                callbacks=[earlyStopping, mcp_save])
                        elif modeltype == 'Regression':
                            earlyStopping = callbacks.EarlyStopping(monitor='val_loss', patience=patience, verbose=0,
                                                                    mode='min',
                                                                    restore_best_weights=True)
                            mcp_save = callbacks.ModelCheckpoint(
                                f'EnsembleModels/{i}_modelloss_iter_{iter}' + model_num + '.h5', verbose=1,
                                save_best_only=True, monitor='val_loss', mode='min')

                            # Compile model and reset history in each ensemble run:
                            model.compile(loss=reg_loss, optimizer=opt, metrics=reg_metrics)
                            history = model.fit(X_train, real_Y_train, validation_data=(X_valid, real_Y_valid),
                                                batch_size=batch_size, epochs=epochs, verbose=1, shuffle=True,
                                                callbacks=[earlyStopping, mcp_save])

                        del history, mcp_save, earlyStopping

                    # Stop Ensemble training loop

                    # Predict based on Ensemble results
                    # Load all models
                    from tensorflow.keras.models import Model, load_model
                    from sincnet import SincConv2D
                    from tensorflow.keras.backend import squeeze

                    # Define custom objects according to network
                    #Daniel: changed to SqueezeLayer instead of squeeze
                    #Option 2: no squeeze custom but lambda
                    #option 3: with squeeze
                    if model_name in ['DeePay_TCN', 'DeePay_TCN_Shuffled']:
                        custom_objects = {'SincConv2D': SincConv2D, 'TCN': TCN}
                    elif model_name in ['Amin_et_al', 'DeePay', 'DeePay_Shuffled', 'DeePay_final', 'DeePay_final_Shuffled']:
                        custom_objects = {'SincConv2D': SincConv2D}
                    else:
                        custom_objects = []

                    models = []
                    for i in range(1, ensemble_num):
                        print(i)
                        if modeltype == 'Classification':
                            if os.path.exists(f'EnsembleModels/{i}_modelacc_iter_{iter}' + model_num + '.h5'):
                                model = load_model(f'EnsembleModels/{i}_modelacc_iter_{iter}' + model_num + '.h5',
                                                   custom_objects=custom_objects, compile=False)
                                models.append(model)
                        elif modeltype == 'Regression':
                            if os.path.exists(f'EnsembleModels/{i}_modelloss_iter_{iter}' + model_num + '.h5'):
                                model = load_model(f'EnsembleModels/{i}_modelloss_iter_{iter}' + model_num + '.h5',
                                                   custom_objects=custom_objects, compile=False)
                                models.append(model)



                    ##For Prediction:
                    # Reshape from one-hot encoding to 1-D array (e.g 1-D array of 0,1,1,0 insted of 2-D array of [1,0],[0,1],[0,1],[1,0])
                    if Y_test.ndim == 2: Y_test = Y_test[:, 1].reshape(-1)
                    if Y_50.ndim == 2: Y_50 = Y_50[:, 1].reshape(-1)
                    if Y35_65.ndim == 2: Y35_65 = Y35_65[:, 1].reshape(-1)
                    if Y20_80.ndim == 2: Y20_80 = Y20_80[:, 1].reshape(-1)


                    # Predict on all models
                    preds = []
                    preds_50 = []
                    preds20_80 = []
                    preds35_65 = []
                    for i in range(ensemble_num - 1):
                        print(i)
                        model = models[i]
                        print('Length of models')
                        print(len(models))
                        print('model prediction shape')
                        print(model.predict(X_test).shape)
                        if modeltype == 'Classification':
                            preds.append(list(model.predict(X_test)[:, 1].reshape(-1) if model.predict(X_test).shape[
                                                                                             1] == 2 else model.predict(
                                X_test).reshape(-1)))
                            preds_50.append(list(model.predict(X_50)[:, 1].reshape(-1) if model.predict(X_50).shape[
                                                                                              1] == 2 else model.predict(
                                X_50).reshape(-1)))
                            preds20_80.append(
                                list(model.predict(X20_80)[:, 1].reshape(-1) if model.predict(X20_80).shape[
                                                                                    1] == 2 else model.predict(
                                    X20_80).reshape(-1)))
                            preds35_65.append(
                                list(model.predict(X35_65)[:, 1].reshape(-1) if model.predict(X35_65).shape[
                                                                                    1] == 2 else model.predict(
                                    X35_65).reshape(-1)))
                            print(np.array(preds).shape)
                        elif modeltype == 'Regression':
                            preds.append(list(model.predict(X_test).reshape(-1)))
                            preds_50.append(list(model.predict(X_50).reshape(-1)))
                            preds20_80.append(list(model.predict(X20_80).reshape(-1)))
                            preds35_65.append(list(model.predict(X35_65).reshape(-1)))
                            print(np.array(preds).shape)


                    ## Save Results to Excel and Figures
                    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_curve, auc, \
                        confusion_matrix, f1_score
                    import seaborn as sns


                    # Define Plotting functions:
                    def plot_confusion_matrix_daniel(y_true, y_pred, figure_path_model, iter, cat_name):
                        import seaborn as sns
                        from sklearn.metrics import confusion_matrix
                        import matplotlib.pyplot as plt
                        import pandas as pd
                        import os

                        # Set font size for all elements
                        plt.rcParams.update({'font.size': 24})  # Adjust the size as needed

                        # Compute confusion matrix
                        cm = confusion_matrix(y_true, y_pred)

                        # Plot confusion matrix
                        plt.figure(figsize=(10, 8))  # Increase figure size
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 18})
                        plt.xlabel('Predicted Label', fontsize=22)
                        plt.ylabel('True Label', fontsize=22)
                        plt.title('Confusion Matrix', fontsize=28)
                        plt.xticks(fontsize=20)
                        plt.yticks(fontsize=20)
                        plt.tight_layout()  # Adjust padding

                        # Save figure
                        plot_filename = f'confusion_iter{iter}_{cat_name}.png'
                        plt.savefig(os.path.join(figure_path_model, plot_filename), bbox_inches="tight")
                        plt.close()

                        # Save y_true and y_pred as an Excel file
                        excel_filename = f'confusion_data_iter{iter}_{cat_name}.xlsx'
                        df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})
                        df.to_excel(os.path.join(figure_path_model, excel_filename), index=False)

                        return


                    def plot_roc_daniel(Y_test, y_pred, figure_path_model, iter, cat_name):
                        import matplotlib.pyplot as plt
                        from sklearn.metrics import roc_curve, auc
                        import pandas as pd
                        import os

                        # Set font size for all elements
                        plt.rcParams.update({'font.size': 24})  # Adjust the size as needed

                        fpr_keras, tpr_keras, thresholds_keras = roc_curve(Y_test.ravel(), y_pred)
                        auc_keras = auc(fpr_keras, tpr_keras)

                        plt.figure(figsize=(10, 8))  # Increase figure size
                        plt.plot([0, 1], [0, 1], 'k--')
                        plt.plot(fpr_keras, tpr_keras, label='AUC = {:.3f}'.format(auc_keras))
                        plt.xlabel('False positive rate', fontsize=22)
                        plt.ylabel('True positive rate', fontsize=22)
                        plt.title('ROC curve', fontsize=28)
                        plt.legend(loc='best', fontsize=22)
                        plt.xticks(fontsize=20)
                        plt.yticks(fontsize=20)
                        plt.tight_layout()  # Adjust padding

                        # Save figure
                        plot_filename = f'ROC_Curve_iter{iter}_{cat_name}.png'
                        plt.savefig(os.path.join(figure_path_model, plot_filename), bbox_inches="tight")
                        plt.close()

                        # Save Y_test and y_pred as an Excel file
                        excel_filename = f'ROC_Data_iter{iter}_{cat_name}.xlsx'
                        df = pd.DataFrame({'Y_true': Y_test.ravel(), 'Y_pred': y_pred})
                        df.to_excel(os.path.join(figure_path_model, excel_filename), index=False)

                        return auc_keras


                    # Calculate scores and append to overall vector if model in this iteration did not crash \
                    if len(preds) > 0:
                        if modeltype == 'Classification':
                            # Find threshold
                            # Option 1:
                            y_scores = np.nanmean(preds, axis=0)
                            y_scores_50 = np.nanmean(preds_50, axis=0)
                            y_scores_20_80 = np.nanmean(preds20_80, axis=0)
                            y_scores_35_65 = np.nanmean(preds35_65, axis=0)

                            print('Checking test, pred shapes,types: test')
                            print(Y_test.shape, y_scores.shape)
                            print('Checking test, pred shapes,types: 50')
                            print(Y_50.shape, y_scores_50.shape)
                            print('Checking test, pred shapes,types: 35_65')
                            print(Y35_65.shape, y_scores_35_65.shape)
                            print('Checking test, pred shapes,types: 20_80')
                            print(Y20_80.shape, y_scores_20_80.shape)

                            thresh = find_threshold(Y_test, y_scores)
                            # thresh=0.5
                            print('thresh thru valid')
                            print(thresh)

                            acc_test = np.round(accuracy_score(Y_test, y_scores > thresh), 4)
                            auc_test = plot_roc_daniel(Y_test, y_scores, figure_path_model, iter, model_name + 'test_35_65')
                            f1_test = np.round(f1_score(Y_test, y_scores > thresh), 4)
                            plot_confusion_matrix_daniel(Y_test, y_scores > thresh, figure_path_model, iter,
                                                         model_name + 'test_35_65')
                            acc_test_vec.append(acc_test)
                            auc_test_vec.append(auc_test)
                            f1_test_vec.append(f1_test)

                            acc_50 = np.round(accuracy_score(Y_50, y_scores_50 > thresh), 4)
                            auc_50 = plot_roc_daniel(Y_50, y_scores_50, figure_path_model, iter, model_name + '35_50_50_65')
                            f1_50 = np.round(f1_score(Y_50, y_scores_50 > thresh), 4)
                            plot_confusion_matrix_daniel(Y_50, y_scores_50 > thresh, figure_path_model, iter,
                                                         model_name + '35_50_50_65')
                            acc_50_vec.append(acc_50)
                            auc_50_vec.append(auc_50)
                            f1_50_vec.append(f1_50)

                            acc_35_65 = np.round(accuracy_score(Y35_65, y_scores_35_65 > thresh), 4)
                            auc_35_65 = plot_roc_daniel(Y35_65, y_scores_35_65, figure_path_model, iter,
                                                        model_name + '20_35_65_80')
                            f1_35_65 = np.round(f1_score(Y35_65, y_scores_35_65 > thresh), 4)
                            plot_confusion_matrix_daniel(Y35_65, y_scores_35_65 > thresh, figure_path_model, iter,
                                                         model_name + '20_35_65_80')
                            acc_35_65_vec.append(acc_35_65)
                            auc_35_65_vec.append(auc_35_65)
                            f1_35_65_vec.append(f1_35_65)

                            acc_20_80 = np.round(accuracy_score(Y20_80, y_scores_20_80 > thresh), 4)
                            auc_20_80 = plot_roc_daniel(Y20_80, y_scores_20_80, figure_path_model, iter,
                                                        model_name + '0_20_80_100')
                            f1_20_80 = np.round(f1_score(Y20_80, y_scores_20_80 > thresh), 4)
                            plot_confusion_matrix_daniel(Y20_80, y_scores_20_80 > thresh, figure_path_model, iter,
                                                         model_name + '0_20_80_100')
                            acc_20_80_vec.append(acc_20_80)
                            auc_20_80_vec.append(auc_20_80)
                            f1_20_80_vec.append(f1_20_80)


                        elif modeltype == 'Regression':
                            y_scores = np.nanmean(preds, axis=0)
                            y_scores_50 = np.nanmean(preds_50, axis=0)
                            y_scores_20_80 = np.nanmean(preds20_80, axis=0)
                            y_scores_35_65 = np.nanmean(preds35_65, axis=0)
                            print('Checking test shapes')
                            print(real_Y_test.shape)
                            print(y_scores.shape)
                            rmse_test_vec.append(mean_squared_error(real_Y_test, y_scores, squared=False))
                            rmse_50_vec.append(mean_squared_error(real_Y_50, y_scores_50, squared=False))
                            rmse_35_65_vec.append(mean_squared_error(real_Y35_65, y_scores_35_65, squared=False))
                            rmse_20_80_vec.append(mean_squared_error(real_Y20_80, y_scores_20_80, squared=False))

                if split_mode == 'ingroup' and split_mode_product == 'inproduct':
                    print('Keeping Training Variables')
                else:
                    # Clear large datasets after training
                    del X_train, X_valid, X_test, X_50, X20_80, X35_65
                    del Y_train, Y_valid, Y_test, Y_50, Y20_80, Y35_65
                    del real_Y_train, real_Y_valid, real_Y_test, real_Y_50, real_Y20_80, real_Y35_65

                    # Delete model and clear TensorFlow session
                    if 'model' in locals():
                        del model
                    tf.keras.backend.clear_session()
                    gc.collect()  # Force Python garbage collection

            #This is after iteration loop
            data = {
                "Model": [model_name + '_start_' +str(time_start) + '_end_' +str(time_end)],
                "Iterations Included": [len(acc_20_80_vec)],
                "Accuracy_20_80": [np.nanmean(acc_20_80_vec)],
                "AUC_20_80": [np.nanmean(auc_20_80_vec)],
                "F1_20_80": [np.nanmean(f1_20_80_vec)],
                "RMSE_20_80": [np.nanmean(rmse_20_80_vec)],
                "Accuracy_20_35_65_80": [np.nanmean(acc_35_65_vec)],
                "AUC_20_35_65_80": [np.nanmean(auc_35_65_vec)],
                "F1_20_35_65_80": [np.nanmean(f1_35_65_vec)],
                "RMSE_20_35_65_80": [np.nanmean(rmse_35_65_vec)],
                "Accuracy_50": [np.nanmean(acc_50_vec)],
                "AUC_50": [np.nanmean(auc_50_vec)],
                "F1_50": [np.nanmean(f1_50_vec)],
                "RMSE_50": [np.nanmean(rmse_50_vec)],
                "Accuracy_test": [np.nanmean(acc_test_vec)],
                "AUC_test_35_65": [np.nanmean(auc_test_vec)],
                "F1_test_35_65": [np.nanmean(f1_test_vec)],
                "RMSE_test_35_65": [np.nanmean(rmse_test_vec)],
            }

            # Convert to DataFrame
            df = pd.DataFrame(data)
            # Append the current results to the cumulative DataFrame
            all_results = pd.concat([all_results, df], ignore_index=True)

            data_stds = {
                "Model": [model_name + '_start_' +str(time_start) + '_end_' +str(time_end)],
                "Iterations Included": [len(acc_20_80_vec)],
                "Accuracy_20_80": [np.nanstd(acc_20_80_vec)],
                "AUC_20_80": [np.nanstd(auc_20_80_vec)],
                "F1_20_80": [np.nanstd(f1_20_80_vec)],
                "RMSE_20_80": [np.nanstd(rmse_20_80_vec)],
                "Accuracy_20_35_65_80": [np.nanstd(acc_35_65_vec)],
                "AUC_20_35_65_80": [np.nanstd(auc_35_65_vec)],
                "F1_20_35_65_80": [np.nanstd(f1_35_65_vec)],
                "RMSE_20_35_65_80": [np.nanstd(rmse_35_65_vec)],
                "Accuracy_50": [np.nanstd(acc_50_vec)],
                "AUC_50": [np.nanstd(auc_50_vec)],
                "F1_50": [np.nanstd(f1_50_vec)],
                "RMSE_50": [np.nanstd(rmse_50_vec)],
                "Accuracy_test": [np.nanstd(acc_test_vec)],
                "AUC_test_35_65": [np.nanstd(auc_test_vec)],
                "F1_test_35_65": [np.nanstd(f1_test_vec)],
                "RMSE_test_35_65": [np.nanstd(rmse_test_vec)],
            }

            # Convert to DataFrame
            df_stds = pd.DataFrame(data_stds)
            # Append the current results to the cumulative DataFrame
            all_results_stds = pd.concat([all_results_stds, df_stds], ignore_index=True)


        # Save the combined results to an Excel file
        #Save in each iteration of times so that if falls we still have the data
        file_path = os.path.join(figure_path_case, "Results_extra_Patience_60.xlsx")
        all_results.to_excel(file_path, index=False)

        file_path_stds = os.path.join(figure_path_case, "Results_extra_STDS_Patience_60.xlsx")
        all_results_stds.to_excel(file_path_stds, index=False)

        print(f"Results saved to {figure_path_case}")





