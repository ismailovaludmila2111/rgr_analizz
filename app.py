import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import xgboost as xgb
import matplotlib.pyplot as plt
from datetime import datetime

st.set_page_config(page_title="HR подбор персонала", layout="wide")
st.title("Цифровой сервис для целевого подбора персонала")
st.markdown("---")

project_path = os.path.dirname(__file__)
db_path = os.path.join(project_path, 'Database', 'hr_service.db')
model_path = os.path.join(project_path, 'models_final.pkl')
csv_path = os.path.join(project_path, 'Resume.csv')

os.makedirs(os.path.dirname(db_path), exist_ok=True)

def init_database():
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            resume_text TEXT NOT NULL,
            category TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT UNIQUE NOT NULL
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ranking_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            resume_id INTEGER,
            category TEXT,
            relevance_score REAL,
            rank INTEGER,
            model_used TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            accuracy REAL,
            f1_score REAL,
            roc_auc REAL,
            training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def load_data_to_db():
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM resumes')
    count = cursor.fetchone()[0]
    if count == 0:
        with st.spinner('Загрузка данных в базу данных...'):
            df = pd.read_csv(csv_path)
            df = df[['Resume_str', 'Category']].dropna()
            categories = df['Category'].unique()
            for cat in categories:
                cursor.execute('INSERT OR IGNORE INTO categories (category_name) VALUES (?)', (cat,))
            for _, row in df.iterrows():
                cursor.execute('INSERT INTO resumes (resume_text, category) VALUES (?, ?)',
                               (row['Resume_str'], row['Category']))
            conn.commit()
    conn.close()

def get_data_from_db():
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query('SELECT id, resume_text, category FROM resumes', conn)
    conn.close()
    return df

def save_metrics_to_db(model_name, accuracy, f1, roc_auc):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO model_metrics (model_name, accuracy, f1_score, roc_auc)
        VALUES (?, ?, ?, ?)
    ''', (model_name, accuracy, f1, roc_auc))
    conn.commit()
    conn.close()

def save_ranking_to_db(session_id, results_df, model_used):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    for _, row in results_df.iterrows():
        cursor.execute('''
            INSERT INTO ranking_results (session_id, resume_id, category, relevance_score, rank, model_used)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (session_id, int(row['id']), row['category'], float(row['score']), int(row['rank']), model_used))
    conn.commit()
    conn.close()

def get_ranking_history():
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query('''
        SELECT session_id, category, relevance_score, rank, model_used, created_at
        FROM ranking_results ORDER BY created_at DESC LIMIT 50
    ''', conn)
    conn.close()
    return df

def plot_feature_importance(model, feature_names, top_n=15):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(indices)), importances[indices], color='steelblue')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Важность признака')
    ax.set_title(f'Топ {top_n} важных признаков')
    plt.tight_layout()
    return fig

def train_models():
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)

    with st.spinner('Обучение моделей (3-5 минут)...'):
        df = get_data_from_db()
        X = df['resume_text'].values
        y = df['category'].values

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        vectorizer = TfidfVectorizer(max_features=1500, stop_words='english')
        X_tfidf = vectorizer.fit_transform(X)
        feature_names = [f'Слово_{i}' for i in range(X_tfidf.shape[1])]

        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

        lr = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
        rf = RandomForestClassifier(n_estimators=80, max_depth=12, random_state=42, n_jobs=-1)
        xgb_model = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0, eval_metric='mlogloss',
            n_jobs=-1
        )

        lr.fit(X_train, y_train)
        rf.fit(X_train, y_train)
        xgb_model.fit(X_train, y_train)

        def calc_metrics(model, name):
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
            save_metrics_to_db(name, acc, f1, auc)
            return {'accuracy': acc, 'f1_score': f1, 'roc_auc': auc}

        metrics = {
            'Логистическая регрессия': calc_metrics(lr, 'Логистическая регрессия'),
            'Random Forest': calc_metrics(rf, 'Random Forest'),
            'XGBoost': calc_metrics(xgb_model, 'XGBoost'),
        }

        data = {
            'models': {
                'Логистическая регрессия': lr,
                'Random Forest': rf,
                'XGBoost': xgb_model,
            },
            'metrics': metrics,
            'vectorizer': vectorizer,
            'label_encoder': label_encoder,
            'feature_names': feature_names,
            'classes': label_encoder.classes_,
        }

        with open(model_path, 'wb') as f:
            pickle.dump(data, f)

        return data

init_database()
load_data_to_db()
data = train_models()

models = data['models']
metrics = data['metrics']
vectorizer = data['vectorizer']
label_encoder = data['label_encoder']
feature_names = data['feature_names']
classes = data['classes']
df = get_data_from_db()

st.subheader("Сравнение методов")

model_labels = ['Логистическая регрессия', 'Random Forest', 'XGBoost']
captions = ['Базовый метод для сравнения', 'Ансамбль (бэггинг)', 'Ансамбль (бустинг)']

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(model_labels[0], f"{metrics[model_labels[0]]['accuracy']:.1%}")
    st.caption(captions[0])
with col2:
    st.metric(model_labels[1], f"{metrics[model_labels[1]]['accuracy']:.1%}")
    st.caption(captions[1])
with col3:
    st.metric(model_labels[2], f"{metrics[model_labels[2]]['accuracy']:.1%}")
    st.caption(captions[2])

st.divider()

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(model_labels))
width = 0.25

acc_values = [metrics[m]['accuracy'] for m in model_labels]
f1_values = [metrics[m]['f1_score'] for m in model_labels]
auc_values = [metrics[m]['roc_auc'] for m in model_labels]

bars1 = ax.bar(x - width, acc_values, width, label='Accuracy', color='royalblue', alpha=0.85)
bars2 = ax.bar(x, f1_values, width, label='F1-Score', color='darkorange', alpha=0.85)
bars3 = ax.bar(x + width, auc_values, width, label='ROC-AUC', color='green', alpha=0.85)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(model_labels)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Значение метрики')
ax.set_title('Сравнение качества моделей')
ax.legend()
st.pyplot(fig)

best_model_name = max(metrics, key=lambda m: metrics[m]['accuracy'])
st.success(f"Лучший результат у модели **{best_model_name}** с точностью {metrics[best_model_name]['accuracy']:.1%}")

st.divider()

st.sidebar.header("Параметры вакансии")
categories = sorted(df['category'].unique())
selected_category = st.sidebar.selectbox("Категория вакансии", categories)
model_choice = st.sidebar.selectbox("Выберите модель", model_labels)
top_n = st.sidebar.slider("Количество кандидатов", 5, 30, 10)

if st.sidebar.button("Найти кандидатов"):
    model = models[model_choice]
    X_all = vectorizer.transform(df['resume_text'])
    probabilities = model.predict_proba(X_all)

    category_encoded = list(classes).index(selected_category)
    df['score'] = probabilities[:, category_encoded]
    df['rank'] = df['score'].rank(ascending=False, method='min').astype(int)

    top_candidates = df.sort_values('score', ascending=False).head(top_n).copy()

    session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_ranking_to_db(session_id, top_candidates, model_choice)

    st.subheader(f"Топ кандидатов: {selected_category}")
    st.info(f"Модель: **{model_choice}** | Точность: {metrics[model_choice]['accuracy']:.1%}")

    for i, (idx, row) in enumerate(top_candidates.iterrows(), 1):
        with st.container():
            c1, c2 = st.columns([1, 5])
            with c1:
                score_pct = row['score']
                if score_pct >= 0.7:
                    st.success(f"{score_pct:.1%}")
                elif score_pct >= 0.4:
                    st.warning(f"{score_pct:.1%}")
                else:
                    st.error(f"{score_pct:.1%}")
            with c2:
                st.markdown(f"**Кандидат {i}**")
                resume_text = row['resume_text']
                if len(resume_text) > 500:
                    resume_text = resume_text[:500] + "..."
                st.text(resume_text)
            st.divider()

    csv = top_candidates[['category', 'score', 'rank', 'resume_text']].to_csv(index=False).encode('utf-8')
    st.download_button("Скачать CSV", csv, f"candidates_{selected_category}.csv", "text/csv")

tab1, tab2, tab3, tab4 = st.tabs(["Структура базы данных", "История поиска", "Важность признаков", "Метрики моделей"])

with tab1:
    st.subheader("Схема базы данных")
    st.code("""
Таблица resumes - хранение резюме
Таблица categories - категории профессий
Таблица ranking_results - история поиска
Таблица model_metrics - метрики моделей
    """)
    
    conn = sqlite3.connect(db_path)
    tables_info = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
    st.write(f"Таблиц в базе данных: {len(tables_info)}")
    
    for table_name in tables_info['name']:
        st.write(f"**{table_name}**")
        df_sample = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        st.dataframe(df_sample, use_container_width=True)
    conn.close()

with tab2:
    st.subheader("Последние результаты поиска")
    history_df = get_ranking_history()
    if len(history_df) > 0:
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("История пуста — запустите поиск кандидатов")

with tab3:
    st.subheader("Важность признаков (Random Forest)")
    fig = plot_feature_importance(models['Random Forest'], feature_names, top_n=15)
    st.pyplot(fig)

with tab4:
    st.subheader("Детальные метрики всех моделей")
    rows = []
    for name in model_labels:
        rows.append({
            'Модель': name,
            'Accuracy': f"{metrics[name]['accuracy']:.4f}",
            'F1-score': f"{metrics[name]['f1_score']:.4f}",
            'ROC-AUC': f"{metrics[name]['roc_auc']:.4f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with st.expander("Информация о датасете"):
    st.write(f"Всего резюме: {len(df)}")
    st.write(f"Категорий: {len(categories)}")
