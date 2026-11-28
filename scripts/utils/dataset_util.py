from datasets import Dataset


def load_data_from_json(path):

    return Dataset.from_json(path)


def load_data_from_pandas(dataframe):

    return Dataset.from_pandas(dataframe)


def load_data_from_dict(content):
    
    return Dataset.from_dict(content)
    

def load_data_from_list(content):
    
    return Dataset.from_list(content)