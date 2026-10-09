from typing import List, Tuple, Union,Optional

import os
import json
import jsonl

def load_json(json_path: str) -> dict:
    '''
    Load a JSON file and return its content as a dictionary.
    
    Args:
        json_path (str): Path to the JSON file.
        
    Returns:
        dict: Content of the JSON file.
        
    Example:
        >>> data = load_json('data.json')
        >>> print(data)
    '''
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    return data

def save_json(
    data: Union[dict, List[dict]],
    json_path: str,
    indent: int = 2,
    format: str = 'json'
    ) -> None:
    '''Save a dictionary or list of dictionaries to a JSON file.
    Args:
        data (Union[dict, List[dict]]): Data to save.
        json_path (str): Path to save the JSON file.
        indent (int, optional): Indentation level for the JSON file. Defaults to 2.
        format (str, optional): Format of the file to save. Defaults to 'json', must be 'json' or 'jsonl'.
    Returns:
        None
    Example:
        >>> data = {'key': 'value'}
        >>> save_json(data, 'data.json')
    '''
    
    if format not in ['json', 'jsonl']:
        raise ValueError("Format must be 'json' or 'jsonl'")
    if format == 'jsonl':
        if not isinstance(data, list):
            raise ValueError("Data must be a list of dictionaries for JSONL format")
        with jsonl.open(json_path, 'w') as f:
            for item in data:
                jsonl.dump(item, f)
    else:
        if not isinstance(data, (dict, list)):
            raise ValueError("Data must be a dictionary or a list of dictionaries for JSON format")
        else:
            with open(json_path, 'w') as f:
                json.dump(data, f, indent=indent)
    print(f"JSON file saved to {json_path}")