"""
Sistema de Recomendação com Fatoração de Matrizes (ALS)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares

# === 1. Gera matriz de avaliações com padrões realistas ===
np.random.seed(None)

num_users = 15
num_items = 10

# Cria "grupos de gosto" simulando padrões
base_preferences = np.array([
    np.linspace(5, 1, num_items),   # gostam de itens do início
    np.linspace(1, 5, num_items),   # gostam de itens do fim
    np.ones(num_items) * 3          # neutros
])

# Atribui cada usuário a um grupo de gosto + ruído
user_groups = np.random.choice(len(base_preferences), size=num_users)
R = np.array([base_preferences[g] + np.random.normal(0, 0.8, num_items)
              for g in user_groups])

# Garante notas no intervalo 1–5
R = np.clip(R, 1, 5)

# Força zeros (ausência de avaliações)
mask = np.random.rand(num_users, num_items) < 0.25  # ~25% ausente
R[mask] = 0

print("=== Matriz de avaliações (R) ===")
print(np.round(R, 2))

# === 2. Converte notas explícitas em feedback implícito (confiança) ===
R_conf = R.copy()
R_conf[R_conf > 0] = 1 + R_conf[R_conf > 0] / 5.0

# === 3. Divide em treino e teste ===
rng = np.random.default_rng()
test_mask = (R > 0) & (rng.random(R.shape) < 0.1)
if not np.any(test_mask):
    test_mask[0, 0] = True

R_train = R_conf.copy()
R_train[test_mask] = 0
R_train_sparse = csr_matrix(R_train)

# === 4. Treina o modelo ALS ===
model = AlternatingLeastSquares(
    factors=2,
    regularization=0.1,
    iterations=40,
    random_state=42
)
model.fit(R_train_sparse.T)

# === 5. Avalia o modelo ===
preds = model.user_factors @ model.item_factors.T
preds = preds.T
preds = (preds - preds.min()) / (preds.max() - preds.min()) * 5

true_ratings = R[test_mask]
pred_ratings = preds[test_mask]

rmse = np.sqrt(np.mean((true_ratings - pred_ratings) ** 2))
mae = np.mean(np.abs(true_ratings - pred_ratings))

print("\n=== Avaliação do modelo ===")
print(f"RMSE: {rmse:.3f}")
print(f"MAE:  {mae:.3f}")

# === 6. Recomendações para um usuário específico ===
user_id = 0
recommended_items, scores = model.recommend(
    user_id, R_train_sparse.T.tocsr()[user_id], N=3
)
print(f"\n=== Recomendações para Usuário {user_id} ===")
for item_id, score in zip(recommended_items, scores):
    score_scaled = (score - scores.min()) / (scores.max() - scores.min()) * 5
    print(f"Item {item_id} → Pontuação estimada: {score_scaled:.2f}")

# === 7. Exibe matrizes fatoradas ===
print("\n=== Informações sobre os fatores latentes ===")
print(f"Número de fatores latentes: {model.factors}")
print(f"Matriz P (usuários × fatores): {model.user_factors.shape}")
print(f"Matriz Q (itens × fatores): {model.item_factors.shape}")

# === 8. Visualização (2 fatores) ===
user_factors = model.user_factors
item_factors = model.item_factors

plt.figure(figsize=(7, 6))
plt.title("Mapa de Fatores Latentes (usuários × itens) — 2 fatores")

plt.scatter(user_factors[:, 0], user_factors[:, 1],
            c='royalblue', label='Usuários', alpha=0.7, s=70)
plt.scatter(item_factors[:, 0], item_factors[:, 1],
            c='orange', label='Itens', alpha=0.7, s=70)

# Adiciona ligações entre o usuário e os itens recomendados
ux, uy = user_factors[user_id]
for item_id, score in zip(recommended_items, scores):
    ix, iy = item_factors[item_id]
    plt.plot([ux, ix], [uy, iy], 'k--', lw=1, alpha=0.5)
    plt.text(ix+0.02, iy+0.02, f"Item {item_id}", fontsize=8, color='darkorange')

plt.text(ux+0.02, uy+0.02, f"Usuário {user_id}", fontsize=9, color='darkblue')
plt.xlabel("Fator latente 1")
plt.ylabel("Fator latente 2")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.3)
plt.show()
