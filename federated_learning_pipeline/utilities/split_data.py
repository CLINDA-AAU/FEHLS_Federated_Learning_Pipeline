import numpy as np
def split_data(eventDf, seed, splitParameter, predictorVariables, mainPredictor, outputLabel):
    ids = eventDf[splitParameter].unique()
    #randomly shuffle the Ids
    np.random.seed(seed)
    np.random.shuffle(ids )
    
    #split data into training, validation, and test group from shuffled Ids
    train_group = ids[0:int(np.floor(len(ids)*0.7))]
    val_group = ids[int(np.floor(len(ids)*0.7)):int(np.floor(len(ids)*0.8) )]
    test_group = ids[int(np.floor(len(ids)*0.8)):]
    
    train_df =  eventDf[eventDf[splitParameter].isin(train_group)]
    test_df =  eventDf[eventDf[splitParameter].isin(test_group)]
    val_df =  eventDf[eventDf[splitParameter].isin(val_group)]

    X_train = np.asarray(train_df[([_ for _ in predictorVariables if _ != mainPredictor])])
    y_train=np.asarray(train_df[outputLabel])
    
    X_test = np.asarray(test_df[([_ for _ in predictorVariables if _ != mainPredictor])])
    y_test=np.asarray(test_df[outputLabel])
    
    X_val = np.asarray(val_df[([_ for _ in predictorVariables if _ != mainPredictor])])
    y_val =np.asarray(val_df[outputLabel])

    
    while (np.mean(y_val) == 1 ) or (np.mean(y_test) == 1) or (np.mean(y_val) == 0 ) or (np.mean(y_test) == 0):
        seed = seed + 10000
        np.random.seed(seed)
        np.random.shuffle(ids )
        
        #split data into training, validation, and test group from shuffled Ids
        train_group = ids[0:int(np.floor(len(ids)*0.7))]
        val_group = ids[int(np.floor(len(ids)*0.7)):int(np.floor(len(ids)*0.8) )]
        test_group = ids[int(np.floor(len(ids)*0.8)):]
        
        train_df =  eventDf[eventDf[splitParameter].isin(train_group)]
        test_df =  eventDf[eventDf[splitParameter].isin(test_group)]
        val_df =  eventDf[eventDf[splitParameter].isin(val_group)]

        X_train = np.asarray(train_df[([_ for _ in predictorVariables if _ != mainPredictor])])
        y_train=np.asarray(train_df[outputLabel])
        
        X_test = np.asarray(test_df[([_ for _ in predictorVariables if _ != mainPredictor])])
        y_test=np.asarray(test_df[outputLabel])
        
        X_val = np.asarray(val_df[([_ for _ in predictorVariables if _ != mainPredictor])])
        y_val =np.asarray(val_df[outputLabel])


    
    return X_train, y_train, X_test, y_test, X_val, y_val, seed
