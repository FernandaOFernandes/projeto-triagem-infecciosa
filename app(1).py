import streamlit as st
import pandas as pd
import time
import agente_triagem as agente

# 1. Configuração da Página
st.set_page_config(page_title="S.I.N.A | Triagem Inteligente", page_icon="⚕️", layout="centered")

# 2. Inicialização da IA (em background)
@st.cache_resource
def inicializar_ia():
    df = agente.carregar_e_preparar_dados()
    modelo_treinado = agente.treinar_modelos(df)
    return modelo_treinado

with st.spinner('Calibrando motores clínicos S.I.N.A...'):
    modelo = inicializar_ia()

# 3. Gerenciamento de Navegação (Página Inicial vs Chat)
if "pagina_ativa" not in st.session_state:
    st.session_state.pagina_ativa = "home"

# --- FUNÇÃO DA PÁGINA INICIAL (LANDING PAGE) ---
def renderizar_home():
    st.markdown("<h1 style='text-align: center; color: #1c83e1; font-size: 70px; margin-bottom: 0;'>S⚕NA</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748b; font-size: 20px;'>Sistema Inteligente de Triagem Clínica</p>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 👑 Bem-vindo ao Centro de Comando Clínico")
    st.write("""
        O S.I.N.A é uma ferramenta avançada de triagem baseada em algoritmos de Machine Learning 
        treinados com dados históricos do DATASUS. Nosso objetivo é auxiliar na identificação 
        precoce de riscos respiratórios e infecciosos.
    """)
    
    # --- SEÇÃO ÉTICA (RUBRICA A3) ---
    st.warning("""
        ### ⚖️ Termo de Isenção e Ética
        **Atenção:** Este sistema é um protótipo de pesquisa acadêmica e uma ferramenta de **suporte à decisão**.
        
        1. **Não Substitui o Médico:** As predições geradas pela IA são baseadas em padrões estatísticos e não constituem um diagnóstico médico definitivo.
        2. **Emergência:** Se o paciente apresentar sintomas graves, procure uma Unidade de Pronto Atendimento (UPA) imediatamente.
        3. **Responsabilidade:** O veredito clínico final é de inteira responsabilidade do profissional de saúde assistente.
        
        Ao clicar em "Iniciar Triagem", você confirma que compreende o caráter experimental e consultivo desta IA.
    """)
    
    if st.button("🚀 INICIAR TRIAGEM INTELIGENTE", use_container_width=True, type="primary"):
        st.session_state.pagina_ativa = "chat"
        st.rerun()

# --- FUNÇÃO DO CHATBOT ---
def renderizar_chat():
    # Botão discreto para voltar à home se necessário
    if st.button("⬅️ Voltar ao Início"):
        st.session_state.pagina_ativa = "home"
        # Limpa variáveis do chat sem quebrar o estado interno
        if "mensagens" in st.session_state: del st.session_state.mensagens
        if "etapa" in st.session_state: del st.session_state.etapa
        if "dados_paciente" in st.session_state: del st.session_state.dados_paciente
        st.rerun()

    st.markdown("<h1 style='text-align: center; color: #1c83e1; margin-bottom: 0;'>S⚕NA</h1>", unsafe_allow_html=True)
    
    # Inicialização da Memória do Chat
    if "mensagens" not in st.session_state:
        st.session_state.mensagens = [{"role": "assistant", "content": "Olá! Sou o assistente S.I.N.A. **Qual é a idade do paciente?**"}]
        st.session_state.etapa = 0  
        st.session_state.dados_paciente = {}

    for msg in st.session_state.mensagens:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    etapa = st.session_state.etapa

    # Fluxo de Chat
    if etapa == 0:
        if prompt_idade := st.chat_input("Digite a idade e pressione Enter"):
            if prompt_idade.isdigit() and 0 <= int(prompt_idade) <= 120:
                idade_int = int(prompt_idade)
                st.session_state.dados_paciente['idade'] = idade_int
                st.session_state.mensagens.append({"role": "user", "content": f"O paciente tem {prompt_idade} anos."})
                st.session_state.proxima_pergunta = f"Idade: **{idade_int} anos**. Apresenta **Febre**?"
                st.session_state.proxima_etapa = 1
                st.session_state.etapa = "pensando"
                st.rerun()
            else:
                st.error("⚠️ Insira uma idade válida (0-120).")

    elif type(etapa) == int and etapa in [1, 2, 3, 4]:
        st.markdown("<p style='color: #64748b; font-size: 14px;'>Selecione:</p>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        fluxo = {
            1: {"campo": "febre", "texto": "Febre", "prox_p": "Apresenta **Tosse**?", "prox_e": 2},
            2: {"campo": "tosse", "texto": "Tosse", "prox_p": "Relata **Dor de Garganta**?", "prox_e": 3},
            3: {"campo": "garganta", "texto": "Dor de Garganta", "prox_p": "Apresenta **Falta de Ar (Dispneia)**?", "prox_e": 4},
            4: {"campo": "dispneia", "texto": "Falta de Ar", "prox_p": None, "prox_e": 5}
        }
        atual = fluxo[etapa]
        with c1:
            if st.button("✅ SIM", use_container_width=True, type="primary"):
                st.session_state.dados_paciente[atual["campo"]] = 1
                st.session_state.mensagens.append({"role": "user", "content": f"Sim, apresenta {atual['texto']}."})
                if atual["prox_p"]:
                    st.session_state.proxima_pergunta = atual["prox_p"]; st.session_state.proxima_etapa = atual["prox_e"]
                    st.session_state.etapa = "pensando"
                else: st.session_state.etapa = "pensando_final"
                st.rerun()
        with c2:
            if st.button("❌ NÃO", use_container_width=True):
                st.session_state.dados_paciente[atual["campo"]] = 0
                st.session_state.mensagens.append({"role": "user", "content": f"Não apresenta {atual['texto']}."})
                if atual["prox_p"]:
                    st.session_state.proxima_pergunta = atual["prox_p"]; st.session_state.proxima_etapa = atual["prox_e"]
                    st.session_state.etapa = "pensando"
                else: st.session_state.etapa = "pensando_final"
                st.rerun()

    elif etapa == "pensando":
        with st.chat_message("assistant"):
            with st.spinner("Analisando..."): time.sleep(1.5)
        st.session_state.mensagens.append({"role": "assistant", "content": st.session_state.proxima_pergunta})
        st.session_state.etapa = st.session_state.proxima_etapa
        st.rerun()

    elif etapa == "pensando_final":
        with st.status("S.I.N.A processando diagnóstico preditivo...", expanded=False) as status:
            d = st.session_state.dados_paciente
            paciente_novo = pd.DataFrame([[d['idade'], d['febre'], d['tosse'], d['garganta'], d['dispneia']]], 
                                         columns=['NU_IDADE_N', 'FEBRE', 'TOSSE', 'GARGANTA', 'DISPNEIA'])
            time.sleep(2)
            try:
                prob = modelo.predict_proba(paciente_novo)[0][1]
                res_modelo = 1 if prob >= 0.40 else 0
            except:
                res_modelo = int(modelo.predict(paciente_novo)[0])
            
            # Regras Clínicas de Segurança (MUITO IMPORTANTE PARA IDOSOS)
            if d['idade'] >= 60 and (d['dispneia'] == 1 or d['febre'] == 1):
                res_final, motivo = 1, "Segurança Geriátrica"
            elif d['dispneia'] == 1 and d['febre'] == 1:
                res_final, motivo = 1, "Protocolo Respiratório Crítico"
            else:
                res_final, motivo = res_modelo, "Análise Preditiva DATASUS"
            status.update(label="Análise finalizada!", state="complete")

        with st.chat_message("assistant"):
            if res_final == 1:
                p = f"🚨 **ALERTA S.I.N.A:** Risco **ELEVADO**.\n\n**Justificativa:** {motivo}.\n\nProcure atendimento médico imediato."
                st.error(p)
            else:
                p = f"✅ **PARECER S.I.N.A:** Risco **ESTÁVEL**.\n\n**Justificativa:** {motivo}.\n\nMonitore os sintomas em isolamento domiciliar preventivo."
                st.success(p) # <-- ADICIONADO: Agora a caixinha verde de estável vai aparecer na tela!
            st.session_state.mensagens.append({"role": "assistant", "content": p})
        st.session_state.etapa = 6

    if st.session_state.etapa == 6:
        if st.button("🔄 Nova Triagem", use_container_width=True):
            # Limpeza otimizada para reiniciar o fluxo sem quebrar a navegação
            if "mensagens" in st.session_state: del st.session_state.mensagens
            if "etapa" in st.session_state: del st.session_state.etapa
            if "dados_paciente" in st.session_state: del st.session_state.dados_paciente
            st.session_state.pagina_ativa = "chat"
            st.rerun()

# --- LOGICA DE EXIBIÇÃO ---
if st.session_state.pagina_ativa == "home":
    renderizar_home()
else:
    renderizar_chat()
