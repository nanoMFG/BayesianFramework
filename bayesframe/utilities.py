import os
import pandas as pd
import bayesframe


def load_data():
    path = bayesframe.__path__[0]
    path += "/data/data.csv"
    if not os.path.isfile(path):
        print("Could not find data file locally. Will download.")
        path = "https://raw.githubusercontent.com/nanoMFG/BayesianFramework/master/bayesframe/data/data.csv"
    return pd.read_csv(path)


def load_test_data():
    path = bayesframe.__path__[0]
    path += "/data/data_test.csv"
    if not os.path.isfile(path):
        print("Could not find test_data file locally. Will download.")
        path = "https://raw.githubusercontent.com/nanoMFG/BayesianFramework/master/bayesframe/data/data_test.csv"
    return pd.read_csv(path)


def load_small_data():
    path = bayesframe.__path__[0]
    path += "/data/data_lowdim.csv"
    if not os.path.isfile(path):
        print("Could not find test_data file locally. Will download.")
        path = "https://raw.githubusercontent.com/nanoMFG/BayesianFramework/master/bayesframe/data/data_lowdim.csv"
    return pd.read_csv(path)
