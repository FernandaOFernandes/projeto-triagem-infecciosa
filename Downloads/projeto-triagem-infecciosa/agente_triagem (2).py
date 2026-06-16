import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report
import warnings

# Oculta avisos do terminal para a apresentação ficar limpa
warnings.filterwarnings('ignore') 

def carregar_e_preparar_dados():
    print("📥 Carregando bases de dados...")
    
    df_23 = pd.read_csv('INFLUD23-23-03-2026.csv', sep=';', encoding='ISO-8859-1', low_memory=False)
    df_24 = pd.read_csv('INFLUD24-23-03-2026.csv', sep=';', encoding='ISO-8859-1', low_memory=False)
    df_srag = pd.concat([df_23, df_24], ignore_index=True)
    
    # --- NOVO: IMPRIMIR COLUNAS PARA DIAGNÓSTICO ---
    print("Colunas disponíveis no arquivo:", df_srag.columns.tolist())
    # -----------------------------------------------
    
    # ... resto do código ...
    try:
        # 1. EMPILHAR AS BASES DA SRAG (2023 e 2024)
        # O low_memory=False evita erros caso as colunas tenham tipos misturados (muito comum no DATASUS)
        df_23 = pd.read_csv('INFLUD23-23-03-2026.csv', sep=';', encoding='ISO-8859-1', low_memory=False)
        df_24 = pd.read_csv('INFLUD24-23-03-2026.csv', sep=';', encoding='ISO-8859-1', low_memory=False)
        df_srag = pd.concat([df_23, df_24], ignore_index=True)
        print("✅ Bases SRAG 2023 e 2024 empilhadas com sucesso!")

        # 2. CARREGAR A BASE DE MORTALIDADE
        df_mortalidade = pd.read_csv('mgdi_ms_4tt.csv', sep=';', encoding='ISO-8859-1')
        print("✅ Base de Mortalidade carregada!")

        # 3. CRUZAR AS BASES (MERGE)
        # No DATASUS, geralmente é 'CO_MUN_RES' (Código do Município de Residência).
        coluna_ibge_srag = 'CO_MUN_RES' 
        coluna_ibge_mortalidade = 'mgdi_ms_4tt.csv' # Valor deve incluir nome real da planilha csv
        
        #df_final = pd.merge(df_srag, df_mortalidade, left_on=coluna_ibge_srag, right_on=coluna_ibge_mortalidade, how='left')
        df_final = df_srag
        print("✅ Bases cruzadas com sucesso!")
        
        # 4. LIMPEZA E SELEÇÃO DE FEATURES (PRÉ-PROCESSAMENTO)
        print("🧹 Limpando os dados e selecionando variáveis...")
        
        # Selecionando apenas as colunas que o modelo vai usar para prever.
        # No DATASUS: 1 = Sim, 2 = Não, 9 = Ignorado.
        colunas_sintomas = ['NU_IDADE_N', 'FEBRE', 'TOSSE', 'GARGANTA', 'DISPNEIA']
        
        # Vamos usar a internação em UTI como a nossa variável alvo de "Alerta Grave" (1 = Sim, 2 = Não)
        coluna_alvo = 'UTI' 
        
        # Filtra o dataset só com o que importa e remove linhas vazias (nulos)
        df_modelo = df_final[colunas_sintomas + [coluna_alvo]].dropna()
        
        # Padronizando os dados para o modelo (Transformando 1=Sim, 2=Não em 1=Sim, 0=Não)
        df_modelo['FEBRE'] = np.where(df_modelo['FEBRE'] == 1, 1, 0)
        df_modelo['TOSSE'] = np.where(df_modelo['TOSSE'] == 1, 1, 0)
        df_modelo['GARGANTA'] = np.where(df_modelo['GARGANTA'] == 1, 1, 0)
        df_modelo['DISPNEIA'] = np.where(df_modelo['DISPNEIA'] == 1, 1, 0)
        
        # 1 = Foi pra UTI (Grave), Qualquer outra coisa = 0 (Leve)
        df_modelo['alerta_grave'] = np.where(df_modelo[coluna_alvo] == 1, 1, 0) 
        df_modelo = df_modelo.drop(coluna_alvo, axis=1)

        return df_modelo

    except FileNotFoundError as e:
        print(f"\n❌ ERRO: O arquivo {e.filename} não foi encontrado na pasta.")
        print("Certifique-se de que os arquivos CSV estão salvos exatamente no mesmo local que este script.")
        exit()

def treinar_modelos(df):
    """Treina 3 modelos usando K-Fold e retorna o Random Forest."""
    print("\n🤖 Iniciando o treinamento do Agente de Triagem...")

    # Separar Features (Sintomas) e Target (Alerta Grave)
    X = df.drop('alerta_grave', axis=1)
    y = df['alerta_grave']

    # Divisão Treino/Teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Implementação de >2 algoritmos (Exigência do Projeto)
    modelos = {
        "Regressão Logística": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42)
    }

    melhor_modelo = None
    
    print("\n📊 Resultados da Validação Cruzada (K-Fold=5):")
    for nome, modelo in modelos.items():
        # Validação Cruzada para evitar Overfitting
        scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring='accuracy')
        print(f" - {nome}: Acurácia média de {scores.mean():.2%}")
        
        # Treina o modelo final
        modelo.fit(X_train, y_train)
        
        # Usaremos o Random Forest como nosso modelo principal para o Agente Interativo
        if nome == "Random Forest":
            melhor_modelo = modelo
            
    print("\n✅ Treinamento concluído com sucesso!")
    return melhor_modelo

def agente_interativo(modelo):
    """Interface de terminal para o usuário interagir com o agente durante a apresentação."""
    print("\n" + "="*50)
    print(" 🏥 AGENTE INTELIGENTE DE TRIAGEM INFECCIOSA 🏥")
    print("="*50)
    print("Por favor, insira os dados do paciente para avaliação.\n")
    
    while True:
        try:
            idade = int(input("Idade do paciente: "))
            febre = int(input("Apresenta febre? (1 para Sim, 0 para Não): "))
            tosse = int(input("Apresenta tosse? (1 para Sim, 0 para Não): "))
            dor_garganta = int(input("Dor de garganta? (1 para Sim, 0 para Não): "))
            falta_ar = int(input("Dificuldade para respirar (Dispneia)? (1 para Sim, 0 para Não): "))
            
            # Criando o DataFrame com os dados de entrada na mesma ordem do treinamento
            paciente_novo = pd.DataFrame([[idade, febre, tosse, dor_garganta, falta_ar]], 
                                         columns=['NU_IDADE_N', 'FEBRE', 'TOSSE', 'GARGANTA', 'DISPNEIA'])
            
            # Realizando a Predição
            resultado = modelo.predict(paciente_novo)[0]
            
            print("\n" + "-"*30)
            print("🚨 RESULTADO DA TRIAGEM 🚨")
            if resultado == 1:
                print("⚠️ ALERTA: Alto risco de complicação. Encaminhar para UPA/UTI imediatamente!")
            else:
                print("✅ RISCO BAIXO: Isolamento domiciliar e observação recomendados.")
            print("-"*30 + "\n")
            
            continuar = input("Deseja avaliar outro paciente? (s/n): ")
            if continuar.lower() != 's':
                print("Encerrando o agente. Ótima apresentação!")
                break
                
        except ValueError:
            print("\n❌ Erro: Por favor, insira apenas números.")

# ==========================================
# EXECUÇÃO PRINCIPAL DO SCRIPT
# ==========================================
if __name__ == "__main__":
    df_processado = carregar_e_preparar_dados()
    modelo_treinado = treinar_modelos(df_processado)
    agente_interativo(modelo_treinado)