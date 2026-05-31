from flask import Flask, render_template, jsonify
import pandas as pd

app = Flask(__name__)


def load_titanic():
    try:
        import seaborn as sns
        df = sns.load_dataset('titanic')
    except Exception:
        # Fallback small sample if seaborn or dataset not available
        df = pd.DataFrame([
            {'survived': 1, 'pclass': 1, 'sex': 'female', 'age': 38},
            {'survived': 0, 'pclass': 3, 'sex': 'male', 'age': 22},
            {'survived': 1, 'pclass': 3, 'sex': 'female', 'age': 26},
            {'survived': 0, 'pclass': 1, 'sex': 'male', 'age': 54},
            {'survived': 1, 'pclass': 2, 'sex': 'female', 'age': 35},
        ])
    # Ensure required columns exist
    for col in ['survived', 'pclass', 'sex', 'age']:
        if col not in df.columns:
            df[col] = pd.NA
    return df


DF = load_titanic()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/data')
def data():
    df = DF.copy()
    # Clean and coerce types
    df = df.dropna(subset=['survived', 'pclass', 'sex'])
    df['survived'] = df['survived'].astype(int)
    # Survival rate by class
    by_class = df.groupby('pclass')['survived'].mean().reset_index()
    by_class['survived_rate'] = (by_class['survived'] * 100).round(2)
    class_data = by_class[['pclass', 'survived_rate']].to_dict(orient='records')
    # Survival rate by sex
    by_sex = df.groupby('sex')['survived'].mean().reset_index()
    by_sex['survived_rate'] = (by_sex['survived'] * 100).round(2)
    sex_data = by_sex[['sex', 'survived_rate']].to_dict(orient='records')
    # Average age by survival
    age_by_surv = df.groupby('survived')['age'].mean().reset_index()
    age_by_surv['age'] = age_by_surv['age'].round(1)
    age_data = age_by_surv.to_dict(orient='records')

    return jsonify({
        'by_class': class_data,
        'by_sex': sex_data,
        'age_by_survival': age_data,
    })


if __name__ == '__main__':
    app.run(debug=True)
