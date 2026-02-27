# Lotomodel IA

App Android-first para Lotomania com:

- API FastAPI que executa ensemble de 3 modelos `.pkl`.
- Mobile Expo React Native com fallback offline.
- Persistencia local de jogos salvos.

## Estrutura

- `api/`: backend com endpoints `GET /health`, `GET /v1/models`, `POST /v1/predict`.
- `mobile/`: app React Native (Expo).
- `docs/`: guias de setup local, deploy no Render e build APK (EAS).
- `render.yaml`: deploy declarativo da API no Render.

## Regras de geracao

- 50 numeros unicos entre `00..99`.
- Balanceamento obrigatorio:
  - 25 pares e 25 impares.
  - 5 numeros por dezena (`00-09`, `10-19`, ..., `90-99`).
- Online: ensemble IA com pesos `rank1=0.5`, `rank2=0.3`, `rank3=0.2`.
- Offline: fallback local com a mesma regra de balanceamento.

## Modelos

Os modelos estao em `api/models/advanced/`:

- `fusion_advanced_rank1.pkl`
- `fusion_advanced_rank2.pkl`
- `fusion_advanced_rank3.pkl`
- `fusion_advanced_leaderboard.json`

Script de sincronizacao:

```powershell
.\scripts\sync_models.ps1
```

## Executar

Veja:

- [docs/local-setup.md](docs/local-setup.md)
- [docs/render-deploy.md](docs/render-deploy.md)
- [docs/apk-build.md](docs/apk-build.md)
