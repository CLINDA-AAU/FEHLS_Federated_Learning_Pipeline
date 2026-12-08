def find_representative_seed (dataframe, event_data, predictorVariables, mainPredictor):
    import pandas as pd
    import numpy as np
    index_offset  = int( len(dataframe)/2 - 3)
    
    performance_array = []
    performance_seed = []
    performance_pr_auc = []
    
    for index_change in range(6):
        index_save = (int(index_offset + index_change))
        performance_pr_auc.append(dataframe.iloc[index_save]['val_pr_auc_norm'])
        median_seed_x_values = dataframe.iloc[index_save]['X_mean']
        median_seed_y_values = dataframe.iloc[index_save]['y_mean']
    
        #step 3 post processing of performance
        a0 =  pd.DataFrame(median_seed_x_values, index=[p for p in predictorVariables if p != mainPredictor]).T
        a0 = a0.assign(medicineEfficacy=median_seed_y_values)
        
        a0 =a0.describe().drop(index=['25%', '50%', '75%']).T
        a0['pos'] = a0['count'] * a0['mean']
        a0 = a0.T
        
        a1 = event_data.drop(columns=['patient']).describe().drop(index=['25%', '50%', '75%']).T
        a1['pos'] = a1['count'] * a1['mean']
        a1 = a1.T
    
        #select most representative to be that with the minumum maximum difference between age, gender, and medicineEfficacyin test set
        tmp1 = abs((a0 - a1)).loc['mean', ['Age', 'Gender', 'medicineEfficacy']]
        tmp1.Age = tmp1.Age / (a1.loc['max', 'Age'] - a1.loc['min', 'Age'] )
        performance_seed.append(dataframe.iloc[index_save].name)
        performance_array.append(max(tmp1))
    
    median_seed_index = np.argmin(performance_array)
    representative_seed = performance_seed[median_seed_index]
    
    return representative_seed