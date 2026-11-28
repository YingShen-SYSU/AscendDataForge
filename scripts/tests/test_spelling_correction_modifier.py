import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_data_from_list
from ops.spelling_correction_modifier import Spelling_Correction_Modifier

def main():
    data = load_data_from_list([
        {"text": "Teh adress is wierd."},
        {"text": "This is corl!!!"},
    ])
    op = Spelling_Correction_Modifier(accelerator="cpu")
    out = op.run(data)
    res = list(out)

    print(res)

if __name__ == "__main__":
    main()
