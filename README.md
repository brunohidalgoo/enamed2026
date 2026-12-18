# 🩺 Observatório ENAMED 2025–2026

Painel interativo em **Streamlit** combinando **macrodados 2025 → 2026**, **backtest do modelo de eficiência (WLS/Bayesiano)** e **microdados individuais anônimos do ENAMED 2026 (INEP/MEC)**, com exportação automática de **Relatório Executivo em PDF** para qualquer faculdade de Medicina do Brasil.

## O que o aplicativo entrega
1. **Curiosidades do ENAMED (Modo Balcão):** leitura acessível para qualquer público, simulador *"Onde essa nota ficaria no Brasil?"*, comparação entre concluintes do 6º ano e médicos já formados (ENARE) e impacto do tempo de prova.
2. **Macrodados 2025 → 2026 & Eficiência (Modo Reitoria):** análise do *Efeito Volume* (Quadrante de Elite), teste estatístico **DiD Bayesiano (Beta-Binomial)** ao vivo, comparativo de concorrentes no mesmo município e backtest do modelo preditivo de 2025.
3. **Microdados 2026 por Faculdade & Exportar PDF:** busca pelo nome real das 388 escolas médicas, distribuição individual (`ARQ3`), salto do internato (4º → 6º ano), raio-X das 7 áreas médicas, perfil socioeconômico agregado em conformidade com a LGPD/Sinaes e geração instantânea de relatório executivo em PDF.

## Base Otimizada para Nuvem
A pasta `dados_cloud/` contém os microdados já limpos e compactados em `.csv.gz` (**~575 KB no total**, carregamento em ~0,2 s), respeitando integralmente a governança de dados do INEP (LGPD e Lei do Sinaes art. 5º, § 9º).

## Como rodar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

---
**Autoria:** Bruno José Hidalgo de Almeida — Médico (UNINOVE, Turma 31 — 2026) | Bacharel em Ciências Atuariais (PUC-SP, 2021).
