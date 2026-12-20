import json

def bare_hand(json_path : str):
    """
    Analyzes a json file containing frame-by-frame glove classifications.
    Returns True if the majority of frames show no glove (classified as "0"),
    False if the majority show a glove (classified as "1").
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    glove = 0  # count of frames with glove (1)
    no_glove = 0  # count of frames without glove (0)

    for frame, value in data.items():
        if value == "0": # 0 : Glove Use
            glove += 1
        elif value == "1": # 1 : Glove Not Use
            no_glove += 1

    # Return True if there are more frames without gloves than with gloves
    return no_glove > glove


if __name__ == "__main__":

    json_path = 'output/SAMPLE_VIDEO.json'
    result = bare_hand(json_path)
    if result:
        print("Bare hand detected: True")
    else:
        print("Bare hand detected: False")