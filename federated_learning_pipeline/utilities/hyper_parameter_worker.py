
##GENERAL FILE SETTINGS
#MAX Workers



import os
import json
import math
import time
import numpy as np
from multiprocessing import Process, Queue

from sklearn.metrics import average_precision_score, make_scorer, mean_squared_error
from multiprocessing import Process, Queue
from sklearn.linear_model import LogisticRegression
import sklearn
import lightgbm as lgb
import sys

from utilities.split_data import split_data

def hyper_parameter_worker(param_list, eventData, out_queue, worker_number, seed_count):
    variation_parameters = ['learning_rate', 'max_depth', 'min_data_in_leaf', 'num_iterations']
    """
    #This script automatically runs the set mount of seeds {seed_count} for the parameters set 
    
    param_list: list of hyperparameter dicts to evaluate
    eventData: dataframe with predictive events
    worker_number
    data: (X_train, X_valid, y_train, y_valid)
    out_queue: multiprocessing.Queue for returning results
    """
    splitParameter = eventData['splitParameter']
    eventDf = eventData['eventDf']
    mainPredictor = eventData['mainPredictor']
    predictorVariables = eventData['predictorVariables']
    outputLabel = eventData['outputLabel']

    results = []
    for seed in range(seed_count):
                    
        seed_start = time.time()
        X_train, y_train, X_test, y_test, X_val, y_val, seed = split_data(eventDf, seed, splitParameter, predictorVariables, mainPredictor, outputLabel)

        
        for params in param_list:
            
            #define mopdel for parameter set
            param_dict = dict(zip(variation_parameters, params))
            param_dict['num_iterations'] = int(param_dict['num_iterations'] )
            param_dict['max_depth'] = int(param_dict['max_depth'] )
            param_dict['min_data_in_leaf'] = int(param_dict['min_data_in_leaf'] )
            param_dict["device_type"] = 'cpu'
            param_dict['n_jobs'] = 1
    
            
            start = time.time()
            #print(params)
            model = lgb.LGBMClassifier(
                            **param_dict,
                verbosity=-1
            )
    
            model.fit(X_train, y_train)
            dur = time.time() - start

            
            # Predict using the best iteration found by early stopping
            test_preds = model.predict_proba(X_test)[:, 1]
            test_auc = float(average_precision_score(y_test, test_preds))
            val_preds = model.predict_proba(X_val)[:, 1]
            valid_auc = float(average_precision_score(y_val, val_preds))


            linearModel = sklearn.linear_model.LogisticRegression(max_iter = 10000)
            linearModel.fit(X_train ,y_train)
            
            
            y_lin_test = linearModel.predict_proba(X_test)
            score_lin_test = average_precision_score(y_test, y_lin_test[:, 1 ])
            lin_test_score = score_lin_test

            
            y_lin_val = linearModel.predict_proba(X_val)
            score_lin_val = average_precision_score(y_val, y_lin_val[:, 1 ])
            lin_val_score = score_lin_val


            results.append({
                            'seed' : seed,
                            "test_score": test_auc,
                            "test_lin_score": lin_test_score,
                            "Params": params,
                            'iter' : param_dict['num_iterations'],
                            'depth' : param_dict['max_depth'],
                            'lr' : param_dict['learning_rate'],
                            'leaves' : param_dict['min_data_in_leaf'],
                            'y_val_pred' : val_preds,
                            'y_test_pred' : test_preds,
                            'y_val_pred_lin' : y_lin_val[:, 1 ],
                            'y_test_pred_lin' : y_lin_test[:, 1 ],
                            'y_val' :  y_val,
                            'y_test' : y_test,
                            'val_pr_auc_norm' :(valid_auc - np.mean(y_val ) )/ (1 - np.mean(y_val)),
                            'test_pr_auc_norm' : (test_auc - np.mean(y_test ) )/ (1 - np.mean(y_test)),    
                            'params' : param_dict,
            })
        seed_dur = time.time() - seed_start

        if worker_number == 0:
            print(f'seed {seed} just finished  : {seed_dur}')
            print(f'Approximate time til completion : {round((seed_count - seed) * seed_dur / 60, 2)} minutes')
            
    print(f'Worker : {worker_number} done')

    out = results
    out_queue.put(out)
