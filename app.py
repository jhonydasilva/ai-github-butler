import logging
import os
import time

import streamlit as st
from dotenv import load_dotenv
from ingest import build_index, revision
from rag import build_chain, preview

load_dotenv()
logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title='AI GitHub Butler', layout='centered', initial_sidebar_state='collapsed')

QUESTIONS = {
    'stack': ('Qual é o stack dele?', "What's his tech stack?", '01 / STACK'),
    'projects': ('Quais projetos ele desenvolveu?', 'What has he built?', '02 / PROJECTS'),
    'backend': ('Mostre um projeto backend', 'Show a backend project', '03 / BACKEND'),
    'docker': ('Ele já utilizou Docker?', 'Has he used Docker?', '04 / DOCKER'),
    'hardest-bug': ('Qual foi o bug mais difícil?', "What's his hardest bug?", '05 / DEBUGGING'),
    'api': ('Como ele integra APIs?', 'How does he integrate APIs?', '06 / APIs'),
    'data': ('Como trabalha com dados?', 'How does he work with data?', '07 / DATA'),
    'production': ('Como resolve problemas em produção?', 'How does he troubleshoot production?', '08 / PRODUCTION'),
}
lang = st.query_params.get('lang', 'pt')
lang = lang if lang in ('pt', 'en') else 'pt'
pt = lang == 'pt'
def tr(a, b):
    return a if pt else b

live = bool(os.getenv('OPENAI_API_KEY', '').strip())

st.markdown('''<style>
.block-container {max-width: 850px; padding-top: 2.1rem; padding-bottom: 2rem;}
.hero {padding: 25px 28px; border: 1px solid #303548; border-radius: 14px; background: linear-gradient(120deg,#151923,#11131b); margin: 10px 0 24px;}
.kicker {color:#a5a9c2; font: 11px monospace; letter-spacing: 2px;}
.hero h1 {font-size: clamp(32px,6vw,52px); letter-spacing:-2.6px; line-height:1.1; margin:12px 0;}
.hero p {color:#aeb5c8; font-size:15px; margin:8px 0 0;}
.terminal {font-family:monospace; font-size:12px; color:#b5f3ce; margin-top:20px; border-top:1px solid #303548; padding-top:14px;}
div[data-testid="stButton"] button {min-height:58px; border:1px solid #303548; border-radius:9px; text-align:left; justify-content:flex-start; font-size:14px; padding:12px 15px;}
div[data-testid="stButton"] button:hover {border-color:#9b9cff;}
</style>''', unsafe_allow_html=True)

head = tr('Meu código responde por mim.', 'Let my code do the talking.')
sub = tr('Uma pergunta. Evidências reais. Zero conversa desnecessária.', 'One question. Real evidence. No unnecessary conversation.')
st.markdown(f'''<div class="hero"><div class="kicker">PORTFOLIO / JHONY DA SILVA / AI GITHUB BUTLER</div><h1>{head}</h1><p>{sub}</p><div class="terminal">&gt; {tr('Não leia meus repositórios. Pergunte ao meu AI.', "Don't read my repos. Ask my AI.")}</div></div>''', unsafe_allow_html=True)
left, right = st.columns([3, 1])
with left:
    st.caption(tr('RAG ATIVO / OpenAI + ChromaDB', 'LIVE RAG / OpenAI + ChromaDB') if live else tr('PRÉVIA LOCAL / trechos reais, sem IA ou API', 'LOCAL PREVIEW / real excerpts, no model or API'))
with right:
    if st.button(tr('English', 'Português'), key='language'):
        st.query_params['lang'] = 'en' if pt else 'pt'
        st.rerun()

@st.cache_resource
def runtime(corpus_version, model):
    return build_chain(build_index())

@st.cache_data(ttl=3600, max_entries=24, show_spinner=False)
def cached_answer(question, language, corpus_version, model, _chain):
    return _chain.invoke({'question': question, 'language': language})

url_state = (lang, st.query_params.get('q', ''))
if st.session_state.get('url_state') != url_state:
    st.session_state.url_state = url_state
    st.session_state.request = ('preset', url_state[1]) if url_state[1] in QUESTIONS else None
    st.session_state.result = None

st.markdown(tr('#### Escolha uma pergunta', '#### Choose a question'))
cols = st.columns(2)
for i, (key, item) in enumerate(QUESTIONS.items()):
    with cols[i % 2]:
        if st.button(item[0 if pt else 1], key=key, use_container_width=True,
                     type='primary' if st.session_state.request == ('preset', key) else 'secondary'):
            st.session_state.request = ('preset', key)
            st.session_state.url_state = (lang, key)
            st.session_state.result = None
            st.query_params['q'] = key
            st.rerun()

st.divider()
answer = st.container(border=True)
st.markdown(tr('##### Outra pergunta', '##### Ask something else'))
with st.form('custom', clear_on_submit=True):
    q = st.text_input(tr('Pergunta', 'Question'), label_visibility='collapsed', max_chars=300,
                      placeholder=tr('Ex.: quais bibliotecas de dados ele usa?', 'e.g. Which data libraries does he use?'), disabled=not live)
    sent = st.form_submit_button(tr('Perguntar', 'Ask'), disabled=not live)
    if sent and q.strip():
        st.session_state.request = ('custom', q.strip())
        st.session_state.result = None
        st.query_params.pop('q', None)
        st.session_state.url_state = (lang, '')
if not live:
    st.caption(tr('Configure OPENAI_API_KEY no arquivo .env para habilitar perguntas livres e RAG real.', 'Set OPENAI_API_KEY in .env to enable free-text questions and live RAG.'))

with answer:
    st.caption(tr('RESPOSTA / EVIDÊNCIAS', 'ANSWER / EVIDENCE'))
    req = st.session_state.request
    if not req:
        st.markdown(tr('**O que você quer descobrir?**', '**What would you like to know?**'))
        st.caption(tr('Selecione uma pergunta acima. Cada trecho aponta para o arquivo original no GitHub.', 'Select a question above. Every excerpt links to the original GitHub file.'))
    else:
        kind, value = req
        question = QUESTIONS[value][0 if pt else 1] if kind == 'preset' else value
        st.markdown('**' + question.replace('*', '') + '**')
        try:
            ver = revision()
            model = os.getenv('OPENAI_CHAT_MODEL', 'gpt-4.1-mini')
            sig = (req, lang, live, ver, model)
            previous = st.session_state.get('result')
            if previous is None or previous[0] != sig:
                start = time.perf_counter()
                with st.spinner(tr('Buscando evidências...', 'Retrieving evidence...')):
                    if live:
                        chain = runtime(ver, model)
                        rows = cached_answer(question, lang, ver, model, chain) if kind == 'preset' else chain.invoke({'question': question, 'language': lang})
                    else:
                        rows = preview(value) if kind == 'preset' else []
                st.session_state.result = (sig, rows, time.perf_counter() - start)
            _, rows, elapsed = st.session_state.result
            if rows:
                for row in rows:
                    st.text(row['text'])
                    st.markdown(f"[{row['label']}]({row['url']})")
                st.caption(tr(f'Tempo desta consulta: {elapsed:.2f}s · trechos no idioma original', f'This request: {elapsed:.2f}s · original-language excerpts'))
            else:
                st.info(tr('Não há evidências suficientes na base atual para responder. Isso não significa que ele não tenha essa experiência.', 'The current knowledge base does not support an answer. This is not proof of a lack of experience.'))
                if not live:
                    st.caption(tr('Na prévia, apenas perguntas com trechos selecionados têm resposta.', 'In preview mode, only questions with curated excerpts have answers.'))
        except Exception:
            logging.exception('Answer failed')
            st.error(tr('Não foi possível responder. Confira a chave, saldo, internet e o terminal do VS Code.', 'Unable to answer. Check your API key, credits, internet and VS Code terminal.'))

st.divider()
st.caption(tr('META DE VALIDAÇÃO · 30 perguntas · 93% de precisão · 1,2s de latência mediana (ainda não medidos).', 'EVALUATION TARGET · 30 questions · 93% accuracy · 1.2s median latency (not yet measured).'))
st.markdown('[GitHub / jhonydasilva](https://github.com/jhonydasilva)')
