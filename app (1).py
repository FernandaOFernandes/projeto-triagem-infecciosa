import streamlit as st
import pandas as pd
import time
import agente_triagem as agente

# 1. Configuração da Página (Corrigido para Triagem)
st.set_page_config(page_title="S.I.N.A | Triagem Inteligente", page_icon="⚕️", layout="centered")

# 2. Conexão com a Base de Dados (via agente_triagem)
@st.cache_resource
def inicializar_ia():
    df = agente.carregar_e_preparar_dados()
    modelo_treinado = agente.treinar_modelos(df) 
    return modelo_treinado

with st.spinner('Conectando ao banco de dados DATASUS e calibrando IA...'):
    modelo = inicializar_ia()

# Header Principal
st.markdown("<h1 style='text-align: center; color: #1c83e1; margin-bottom: 0;'>S⚕NA</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #64748b; margin-bottom: 2rem;'>SISTEMA INTELIGENTE DE TRIAGEM CLÍNICA</p>", unsafe_allow_html=True)

# 3. Inicialização da Memória do Chat
if "mensagens" not in st.session_state:
    st.session_state.mensagens = [
        {"role": "assistant", "content": "Olá! Sou o assistente S.I.N.A. Vamos iniciar a triagem clínica do paciente. \n\nPara começar, **qual é a idade do paciente?**"}
    ]
    st.session_state.etapa = 0  # 0: Idade, 1: Febre, 2: Tosse, 3: Garganta, 4: Dispneia, 5: Fim
    st.session_state.dados_paciente = {}

# 4. Exibição do Histórico (Nativo do Streamlit: Assistant à esquerda, User à direita)
for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. Painel de Input Dinâmico (Fica na parte inferior de forma estável)
etapa = st.session_state.etapa

# ETAPA 0: Entrada da Idade de forma livre
if etapa == 0:
    if prompt_idade := st.chat_input("Digite a idade do paciente (ex: 45) e pressione Enter"):
        if prompt_idade.isdigit():
            # Guarda os dados e avança
            st.session_state.dados_paciente['idade'] = int(prompt_idade)
            st.session_state.mensagens.append({"role": "user", "content": f"O paciente tem {prompt_idade} anos."})
            st.session_state.mensagens.append({"role": "assistant", "content": "Entendido. O paciente apresenta **Febre**?"})
            st.session_state.etapa = 1
            st.rerun()
        else:
            st.error("Por favor, introduza uma idade válida (apenas números).")

# ETAPAS 1 a 4: Restrição por botões para evitar erros de escrita da utilizadora
elif etapa in [1, 2, 3, 4]:
    st.markdown("<p style='color: #64748b; font-size: 14px; margin-bottom: 5px;'>Selecione uma opção:</p>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    # Mapeamento de perguntas e chaves
    fluxo = {
        1: {"campo": "febre", "texto_user": "Apresenta Febre", "proxima_pergunta": "O paciente apresenta **Tosse**?", "proxima_etapa": 2},
        2: {"campo": "tosse", "texto_user": "Apresenta Tosse", "proxima_pergunta": "O paciente relata **Dor de Garganta**?", "proxima_etapa": 3},
        3: {"campo": "garganta", "texto_user": "Apresenta Dor de Garganta", "proxima_pergunta": "O paciente apresenta **Falta de Ar (Dispneia)**?", "proxima_etapa": 4},
        4: {"campo": "dispneia", "texto_user": "Apresenta Falta de Ar", "proxima_pergunta": None, "proxima_etapa": 5}
    }
    
    atual = fluxo[etapa]
    
    with col1:
        if st.button("✅ SIM", use_container_width=True, type="primary"):
            st.session_state.dados_paciente[atual["campo"]] = 1
            st.session_state.mensagens.append({"role": "user", "content": f"🟢 Sim, {atual['texto_user']}."})
            
            if atual["proxima_pergunta"]:
                st.session_state.mensagens.append({"role": "assistant", "content": atual["proxima_pergunta"]})
            
            st.session_state.etapa = atual["proxima_etapa"]
            st.rerun()
            
    with col2:
        if st.button("❌ NÃO", use_container_width=True):
            st.session_state.dados_paciente[atual["campo"]] = 0
            st.session_state.mensagens.append({"role": "user", "content": f"⚪ Não, não {atual['texto_user'].lower()}."})
            
            if atual["proxima_pergunta"]:
                st.session_state.mensagens.append({"role": "assistant", "content": atual["proxima_pergunta"]})
            
            st.session_state.etapa = atual["proxima_etapa"]
            st.rerun()

# ETAPA 5: Processamento Final com o Modelo de ML
elif etapa == 5:
    st.markdown("---")
    with st.status("S.I.N.A a cruzar dados com o histórico epidemiológico do DATASUS...", expanded=True) as status:
        time.sleep(1.5)
        
        # Recupera os dados guardados na memória do chat
        d = st.session_state.dados_paciente
        
        # Cria o DataFrame exatamente com as colunas do seu treino (GARGANTA incluído)
        paciente_novo = pd.DataFrame([[d['idade'], d['febre'], d['tosse'], d['garganta'], d['dispneia']]], 
                                     columns=['NU_IDADE_N', 'FEBRE', 'TOSSE', 'GARGANTA', 'DISPNEIA'])
        
        # Executa a predição real da IA
        resultado = modelo.predict(paciente_novo)[0]
        status.update(label="Análise preditiva concluída!", state="complete")
    
    # Exibe o parecer final do Agente
    with st.chat_message("assistant"):
        if resultado == 1:
            parecer = "🚨 **PARECER DO AGENTE S.I.N.A:** Risco de complicação respiratória **ELEVADO**. O perfil clínico deste paciente correlaciona-se estatisticamente com casos que evoluíram para internamento em UTI nas bases do DATASUS. \n\n**Ação recomendada:** Encaminhamento imediato para cuidados hospitalares e monitorização de oxigénio."
            st.error(parecer)
            st.session_state.mensagens.append({"role": "assistant", "content": parecer})
        else:
            parecer = "✅ **PARECER DO AGENTE S.I.N.A:** Perfil clínico considerado **ESTÁVEL**. Os sintomas apresentados não demonstram forte correlação com desfechos graves no histórico epidemiológico analisado. \n\n**Ação recomendada:** Isolamento domiciliário preventivo, tratamento dos sintomas e reavaliação em caso de agravamento do quadro."
            st.success(parecer)
            st.session_state.mensagens.append({"role": "assistant", "content": parecer})
            
    st.session_state.etapa = 6

# Botão de reinicialização após o diagnóstico
if st.session_state.etapa == 6:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Iniciar Nova Triagem", use_container_width=True):
        st.session_state.clear()
        st.rerun()