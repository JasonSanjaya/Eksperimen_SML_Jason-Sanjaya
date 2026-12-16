import numpy as np
import pandas as pd
from pathlib import Path

FEATURES = ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280_od315_of_diluted_wines', 'proline']
COLUMNS = FEATURES + ['target']

def preprocess_data(data):
    """Pembersihan deterministik, sama dengan langkah manual notebook."""
    if set(data.columns) != set(COLUMNS):
        raise ValueError('Skema dataset tidak sesuai dengan 13 fitur dan target')
    clean = data[COLUMNS].copy()
    clean = clean.apply(pd.to_numeric, errors='coerce')
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna().drop_duplicates().reset_index(drop=True)
    clean = clean.loc[clean['target'].isin([0, 1, 2])].copy()
    clean['target'] = clean['target'].astype(int)
    if set(clean['target']) != {0,1,2}:
        raise ValueError('Dataset harus memuat ketiga kelas')
    return clean

if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    result = preprocess_data(pd.read_csv(base.parent / 'wine_raw.csv'))
    output = base / 'wine_preprocessing.csv'
    result.to_csv(output, index=False)
    print(f'Dataset siap dilatih: {result.shape}; {output}')
