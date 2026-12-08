#We come up with a seed model evalutation function
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score

import copy
import matplotlib.pyplot as plt

import os, sys, pickle
import pandas as pd
import numpy as np
import lightgbm as lgb
import sklearn
from sklearn.metrics import average_precision_score, make_scorer, confusion_matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score

#We come up with a seed model evalutation function
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score

import shap
from utilities.split_data import split_data
#we need to add shap values to the pipeline

def seed_model_evaluation(seed, eventData, lgbModel, feature_names, lgbModel2 = False):
    
    splitParameter = eventData['splitParameter']
    eventDf = eventData['eventDf']
    mainPredictor = eventData['mainPredictor']
    predictorVariables = eventData['predictorVariables']
    outputLabel = eventData['outputLabel']

    X_train, y_train, X_test, y_test, X_val, y_val, seed = split_data(eventDf, seed, splitParameter, predictorVariables, mainPredictor, outputLabel)
    




    # Predict using the best iteration found by early stopping
    try  :
    
        test_preds = lgbModel.predict_proba(X_test)[:, 1]
        val_preds = lgbModel.predict_proba(X_val)[:, 1]
    except :
        test_preds = lgbModel.predict(X_test)
        val_preds = lgbModel.predict(X_val)

    
    valid_auc = float(average_precision_score(y_val, val_preds))
    test_auc = float(average_precision_score(y_test, test_preds))


    linearModel = sklearn.linear_model.LogisticRegression(max_iter = 10000)
    linearModel.fit(X_train ,y_train)
    
    
    y_lin_test = linearModel.predict_proba(X_test)
    score_lin_test = average_precision_score(y_test, y_lin_test[:, 1 ])
    lin_test_score = score_lin_test

    
    y_lin_val = linearModel.predict_proba(X_val)
    score_lin_val = average_precision_score(y_val, y_lin_val[:, 1 ])
    lin_val_score = score_lin_val
    
    
    seedEval = {'seed' : seed, 
                'pr_auc' : [],
                "valid_score": valid_auc,
                "valid_lin_score": lin_val_score,
                "test_score": test_auc,
                "test_lin_score": lin_test_score,
                'y_val_pred' : val_preds,
                'y_test_pred' : test_preds,
                'y_val' :  y_val,
                'y_test' : y_test,
                'val_pr_auc_norm' :(valid_auc - np.mean(y_val ) )/ (1 - np.mean(y_val)),
                'test_pr_auc_norm' : (test_auc - np.mean(y_test ) )/ (1 - np.mean(y_test)),
                'val_roc_auc' : roc_auc_score(y_val, val_preds),
                'test_roc_auc' : roc_auc_score(y_test, test_preds),
                'y_lin_test' : y_lin_test,
                   'y_lin_val' : y_lin_val,
}

    
    if type(lgbModel) == sklearn.linear_model._logistic.LogisticRegression:
        seedEval['importance'] = []
        seedEval['shap'] = []
    else:
        
        if lgbModel2 != False:
            yProba = np.divide(lgbModel.predict(X_test), 2) + np.divide(lgbModel2.predict(X_test), 2)
            try:
                lgbModel.predict(X_test)
                lgbModel2.predict(X_test)
                seedEval['importance'] = np.divide(lgbModel.feature_importance() +  lgbModel2.feature_importance(), 2)
        
            except :
                lgbModel.predict(X_test)
                lgbModel2.predict(X_test)
                seedEval['importance'] = np.divide(lgbModel.feature_importances_+ lgbModel2.feature_importances_, 2)
        
        else:
            try :
                yProba = lgbModel.predict_proba(X_test) 
                
            except: 
                yProba = lgbModel.predict(X_test)         #yProba = [ 1 if y >thrshold else 0 for y in yProba]
            
            try:
                seedEval['importance'] = lgbModel.feature_importance()
        
            except :
                seedEval['importance'] = lgbModel.feature_importances_

        explainer = shap.Explainer(lgbModel, X_train, feature_names = feature_names )
        shap_values = explainer(X_test, check_additivity=False)
    
        coeff_list_1 = []
        coeff_list_2 = []
        power_array = []
        
        #we start by normalizing age data
        for var in range(len(feature_names)):
            shVals = copy.deepcopy(shap_values)
            shValues = shVals.values
            shData = shVals.data
            shData[:, 0] = shData[:, 0]/(90-18) #normalize age in a special manner
            
            power_array.append(np.mean(np.abs(shVals.values[:, var])))
            
            shData[:, var]
            if (np.mean(shData[:, var]) == 0) or (np.mean(shData[:, var]) == 1) :
                y_coeff_1 = 0
                y_coeff_2 = 0
            else:
                y_coeff_2 =  np.mean(shValues[:, var] /(  shData[:, var] -0.5 ))
                y_coeff_1 = np.corrcoef(  shValues[:, var], shData[:, var] )
                try:
                    y_coeff_1 = np.polyfit(  shData[:, var], shValues[:, var], 1 )
                except:
                    y_coef_1 = 0
                    
            #y_coeff_1 = y_coeff_1[0]

        
            coeff_list_1.append(y_coeff_1)
            coeff_list_2.append(y_coeff_2)
        y_coeff_1 = np.polyfit(  shData[:, 0], shValues[:, 0], 1 )

        bias_array = shVals.base_values
        shap_res = pd.DataFrame({'shap_power' : power_array, 'shap_coeffs_1' : coeff_list_1, 'shap_coeffs_2' : coeff_list_2, 'shap_bias' : bias_array[0]}, index = [feature_names])
        shap_res['contribution'] = shap_res['shap_power'] * shap_res['shap_coeffs_2']
        seedEval['shap'] = shap_res

    try :
        yProba = lgbModel.predict_proba(X_test) 
    except: 
        yProba = lgbModel.predict(X_test) 

    if len(np.shape(yProba)) > 1 :
        yProba = yProba[:, 1]
    
    seedEval['pr_auc'] = average_precision_score(y_test, yProba  )


    
    try :
        seedEval['roc_auc'] = roc_auc_score(y_test, yProba)
        cMatrix = confusion_matrix(y_test,     np.round(yProba))
        seedEval['ppv'] = (cMatrix[1, 1]  / (cMatrix[1, 1] + cMatrix[0, 1] ) )
        seedEval['accuracy'] = (cMatrix[1,1] + cMatrix[0, 0] ) / (np.sum(cMatrix) )
        seedEval['Tn'] =cMatrix[0, 0]
        seedEval['Fn'] =cMatrix[1, 0]
        seedEval['Tp'] =cMatrix[1, 1]
        seedEval['Fp'] =cMatrix[0, 1]    
        seedEval['precision'] =  seedEval['Tp'] / ( seedEval['Tp'] +  seedEval['Fp'])
        seedEval['sample_mean'] = np.mean(y_test)
        seedEval['f1'] = f1_score(y_test, np.round(yProba) )
        seedEval['recall'] = seedEval['Tp'] / (seedEval['Tp'] + seedEval['Fn'])
    
    except:
        print('something went wrong with seed evaluation')
        seedEval['roc_auc'] =False 
        print(np.round(yProba))
        if (list(np.array(y_test)) == list(np.array(np.round(yProba)))):
            cMatrix = np.array([[0, 0] , [0, len(y_test)]])
            print(cMatrix)
        else : 
            cMatrix = confusion_matrix(y_test,     np.round(yProba))
        
        
        seedEval['ppv'] = (cMatrix[1, 1]  / (cMatrix[1, 1] + cMatrix[0, 1] ) )
        seedEval['accuracy'] = (cMatrix[1,1] + cMatrix[0, 0] ) / (np.sum(cMatrix) )
        seedEval['Tn'] =cMatrix[0, 0]
        seedEval['Fn'] =cMatrix[1, 0]
        seedEval['Tp'] =cMatrix[1, 1]
        seedEval['Fp'] =cMatrix[0, 1]    
        seedEval['precision'] =  seedEval['Tp'] / ( seedEval['Tp'] +  seedEval['Fp'])
        
        seedEval['sample_mean'] = np.mean(y_test)
        seedEval['f1'] = f1_score(y_test, np.round(yProba) )
        seedEval['recall'] = seedEval['Tp'] / (seedEval['Tp'] + seedEval['Fn'])




    
    seedEval['X_mean'] =[np.mean(X_test[:, i]) for i in range(len(X_test[0, :]))]
    seedEval['X_count'] =[np.sum(X_test[:, i]) for i in range(len(X_test[0, :]))]
    seedEval['y_mean'] = np.mean(y_test)
    seedEval['pr_auc_norm'] = (seedEval['pr_auc'] - np.mean(y_test ) )/ (1 - np.mean(y_test))
    seedEval['model'] = lgbModel
    seedEval['y_predict'] = yProba
    seedEval['y_test'] = y_test

    
    
    return seedEval








