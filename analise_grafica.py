import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Carregar os resultados
try:
    df = pd.read_csv('benchmark_results.csv')
    
    # Criar o painel de visualização
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.set_theme(style="white")

    # --- GRÁFICO 1: O Impacto Real (MCC vs Imbalance) ---
    # Mostra a queda de performance com uma linha de tendência
    sns.regplot(data=df, x='imbalance', y='mcc', ax=axes[0, 0], color='#2c3e50', line_kws={"color": "red"})
    axes[0, 0].set_title('Correlação: Desequilíbrio vs. Qualidade (MCC)', fontsize=14)
    axes[0, 0].set_xscale('log')

    # --- GRÁFICO 2: Comparação de Distribuição de Densidade ---
    # Mostra onde se concentram os resultados das tuas métricas
    sns.kdeplot(data=df['balanced_accuracy'], fill=True, label='Balanced Accuracy', ax=axes[0, 1])
    sns.kdeplot(data=df['mcc'], fill=True, label='MCC', ax=axes[0, 1])
    axes[0, 1].set_title('Densidade de Scores (Onde o modelo mais acerta)', fontsize=14)
    axes[0, 1].legend()

    # --- GRÁFICO 3: Comparação Direta (Scatter Plot) ---
    # Mostra se a Balanced Accuracy e o MCC concordam um com o outro
    sns.scatterplot(data=df, x='balanced_accuracy', y='mcc', hue='imbalance', size='imbalance', palette='viridis', ax=axes[1, 0])
    axes[1, 0].set_title('B. Accuracy vs. MCC (Cores por Desequilíbrio)', fontsize=14)

    # --- GRÁFICO 4: Matriz de Correlação ---
    # Isto é "ouro" para relatórios técnicos
    corr = df[['imbalance', 'balanced_accuracy', 'f1', 'mcc']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1, 1])
    axes[1, 1].set_title('Matriz de Correlação entre Variáveis', fontsize=14)

    plt.tight_layout()
    plt.savefig('analise_tecnica_knn.png')
    plt.show()
    
    print("✅ Dashboard técnico gerado! Verifica o ficheiro 'analise_tecnica_knn.png'.")

except Exception as e:
    print(f"❌ Ocorreu um erro: {e}")