import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv('reviews.csv')
print(df.head(3))
print('Классы:', df['label'].value_counts().to_dict())
print('Слова:', df['text'].iloc[0].lower().split())

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25,
    stratify=df['label'], random_state=42)

print('Train:', len(X_train), 'Test:', len(X_test))

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, random_state=42)
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

print('Accuracy:', round(accuracy_score(y_test, pred), 3))
print('Матрица ошибок (labels=[0,1]):')
print(confusion_matrix(y_test, pred, labels=[0, 1]))

vec = pipe.named_steps['tfidfvectorizer']
print('Словарь:', len(vec.get_feature_names_out()))
print('Форма TF-IDF на test:', vec.transform(X_test).shape)

examples = [
    'отличная игра',
    'плохая игра',
    'не плохая игра',
    'ну просто гениально зависает'
]
for text, label, probs in zip(examples,
                              pipe.predict(examples),
                              pipe.predict_proba(examples)):
    print(f'{text!r:45} -> {label}  p(1)={round(probs[1], 3)}')

my_reviews = [
    ('прекрасная игра с отличной графикой и музыкой', 1),
    ('ужасная игра постоянно зависает и тормозит', 0),
    ('ну конечно, «отличная» игра: всё сломалось в первый же день', 0),
]
texts = [t for t, _ in my_reviews]
true_labels = [l for _, l in my_reviews]
preds = pipe.predict(texts)
probs = pipe.predict_proba(texts)

for (t, true_l), p, pr in zip(my_reviews, preds, probs):
    match = '✓' if p == true_l else '✗'
    print(f'{match} {t!r}')
    print(f'    моя метка={true_l}, прогноз={p}, p(1)={round(pr[1], 3)}')

X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    stratify=y_train, random_state=42)

pipe_uni = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 1)),
    LogisticRegression(max_iter=1000, random_state=42)
)
pipe_bi = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, random_state=42)
)

pipe_uni.fit(X_tr2, y_tr2)
pipe_bi.fit(X_tr2, y_tr2)

acc_uni = accuracy_score(y_val, pipe_uni.predict(X_val))
acc_bi = accuracy_score(y_val, pipe_bi.predict(X_val))

print(f'Unigram  (1,1): val accuracy = {round(acc_uni, 3)}')
print(f'Uni+Bi   (1,2): val accuracy = {round(acc_bi, 3)}')

probe = ['не плохая игра']
print('Unigram  ->', pipe_uni.predict(probe)[0],
      'p(1)=', round(pipe_uni.predict_proba(probe)[0][1], 3))
print('Uni+Bi   ->', pipe_bi.predict(probe)[0],
      'p(1)=', round(pipe_bi.predict_proba(probe)[0][1], 3))

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['unigram (1,1)', 'uni+bi (1,2)'], [acc_uni, acc_bi],
       color=['#4C72B0', '#55A868'])
ax.set_ylim(0, 1)
ax.set_ylabel('Validation accuracy')
ax.set_title('Сравнение ngram_range на validation')
for i, v in enumerate([acc_uni, acc_bi]):
    ax.text(i, v + 0.02, f'{v:.3f}', ha='center')
fig.tight_layout()
fig.savefig('ngram_compare.png', dpi=150)
plt.close(fig)
print('Сохранено: ngram_compare.png')

unknown = ['квазипиксель']
vec_transform = vec.transform(unknown)
print('nnz (число ненулевых признаков):', vec_transform.nnz)
print('Прогноз классификатора:', pipe.predict(unknown)[0])
print('p(1)=', round(pipe.predict_proba(unknown)[0][1], 3))

borderline = [
    'игра не плохая, но и не хорошая',
    'не могу сказать, что игра плохая',
    'игра как бы и неплохая, но бесит',
]
for t in borderline:
    p = pipe.predict([t])[0]
    pr = pipe.predict_proba([t])[0][1]
    print(f'{t!r:45} -> {p}  p(1)={round(pr, 3)}')

out = pd.DataFrame({
    'text': X_test.values,
    'true': y_test.values,
    'pred': pred,
    'p1': pipe.predict_proba(X_test)[:, 1]
})
out.to_csv('predictions.csv', index=False)
print('\nСохранено: predictions.csv')