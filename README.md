# n-core-rl

N-core의 **강화학습 부분**만 떼어 낸 저장소입니다. Dinosaur(NeuralGCM의 spectral 코어) primitive equation에 붙일 보정 방정식을
강화학습으로 찾습니다. 코어 전체(manifold, hybrid, assimilation, KAI plugin 등)는 n-core에 남아 있고, `ncore/`에는 RL이 import하는 모듈만 들어 있습니다.

같은 내용이 `n-core-rl.zip`에도 있습니다(12-29에 더한 `ncore/chaos`는 zip에 없습니다).

## 어트랙터를 보상으로 쓰는 강화학습 (`ncore/chaos`, 12-29)

LLM 없이 가는 새 방향입니다. 불완전한 모델에 물리 보정 항을 더하고 그 세기를 정책이 정합니다. 보상은 참 계의
어트랙터입니다: 에너지 순환(태양 가열 → zonal 유효 위치 → eddy 유효 위치 → eddy 운동 → zonal 운동 에너지), EP flux와
파동의 기하(지형파 포함), 단기 어트랙터와 로스비 위상 속도, 엔트로피. 학습은 CEM-RL이 하고, 방정식의 구조는 Edit Flow가
제안하며, 어트랙터는 flow matching으로 생성할 수 있습니다. 1단계는 HydroGym의 Kolmogorov 흐름과 2층 준지균 모델,
2단계는 Dinosaur 코어이고 참 계는 **ERA5 자체**입니다.

2단계의 대기는 스케일별로도 읽습니다(전파수별 스펙트럼과 캐스케이드, 로스비 파동과 파속). 예보는 위상 공간의 확률
밀도로 보고(리우빌 방정식), 스케일마다 궤적을 따라갈 수 있는 선행 시간을 재서 강화학습 로드맵의 조건으로 씁니다.

설계, 결과(풀리지 않은 것 포함), 실행 방법은 [`docs/chaos_rl.md`](docs/chaos_rl.md)에 있습니다.

```bash
python -m pytest tests/test_chaos_*.py                                  # 43개
python scripts/chaos/train.py --task kolmogorov --generations 40        # 1단계 (hydrogym[jax] 필요)
python scripts/chaos/era5_fetch.py --out data/era5                      # ERA5 2010~2019, 1.6 GB, 1분
python scripts/chaos/train.py --task earth --data data/era5             # 2단계, ERA5가 환경
python scripts/chaos/diagnose.py --data data/era5                       # 스케일, 로스비 파동, 예보 밀도, 생성 어트랙터 검증
```

아래부터는 기존 탐색 코드(`scripts/discovery`)의 설명입니다.

## 무엇을 학습하나

- **방정식**: 항 = 연직 강도 c(p) × 상태 배수(speed, stab, ...) × 본체(Adv, Rot, Lap, ...). 항마다 조건(해, 위도, 안정도, 풍속, 습도, 와도, 연직 운동, 계절)별 강도를 가집니다.
- **행동**: 항 추가, 강도 변경, 제거. 전체(whole) / 동서 평균(mean) / 에디(eddy)로 나눕니다.
- **보상**: 1~10일 오차, 21~40일 통계, 101~118일 통계, 오차 성장률, 열수지. **낮을수록 좋습니다.**
- **가치망**: 지금까지 시도한 모든 변경으로 학습하는 작은 신경망 앙상블 (`learn()`)

## 어디부터 볼까

| 파일 | 역할 |
|---|---|
| `scripts/discovery/rl_parts_season.py` | **현재 RL 본체**: 사이클, 118일 시험, eps, 저장과 재개 |
| `scripts/discovery/parts_split_season.py` | 항 정의, guide, 보상, 가치망, 행동 선택 |
| `scripts/discovery/split_lib_season.py` | 조건 8종 |
| `scripts/discovery/rl_eq.py` | 공통 머리: 시뮬레이터 설정, 항의 본체, 예보 |
| `ncore/discovery/dino_reward.py` | 환경: Dinosaur 코어와 ERA5 |
| `scripts/discovery/tree_ref.py`, `tree_small.py` | 장기 통계와 시작일 / 작은 트리 기준선 |
| `scripts/discovery/memory_form.py`, `mem_states.py` | 감쇠, 메모리, 노이즈 시험 (12-28) |
| `scripts/discovery/split_prep*.py`, `season_merge.py`, `split_ref.py`, `far_ref.py` | 입력 준비 |

이전 단계: `rl_eq` → `rl_split` → `rl_full` → `rl_parts` → `rl_parts_lead` → `rl_parts_season`.
스크립트는 서로의 소스를 `exec(open(...).read().split(...))`로 이어 씁니다. 파일 이름이나 구분 문자열을 바꾸면 다른 스크립트가 깨지며, 항상 저장소 루트에서 실행해야 합니다.

## 상태와 결과

- `runs/rl_parts/parts.pkl`: 9사이클까지의 RL 상태 (재개용). `parts.log`, `parts.json`: 기록
- `runs/rl_split/*_0.pkl`: 이전 탐색 (rl / guide / random, 조건 유무)
- `runs/memform/trial.log`: 메모리 시험. **이 표의 "days 101-118" 열은 무효입니다.** `memory_form.py`의 `long()`이 120일 이상일 때만 그 통계를 내는데 118일로 돌려서 0이 들어갔습니다.

## 실행

시험한 버전: Python 3.11, jax 0.10.2, dinosaur 1.5.1, torch 2.14.1, numpy 2.4.6, sympy 1.14.0.

```bash
export NCORE_SIX=/path/to/era5_1p5_6h/kaiday      # <year>.npy, [4*days, 67, 121, 240], 00/06/12/18 UTC
source runs/ngcm_env.sh                           # GPU=5가 기본값: GPU=0 처럼 바꿀 수 있음
python runs/thp_off.py python -u scripts/discovery/rl_parts_season.py out=parts hours=48   # parts.pkl에서 재개
touch runs/rl_parts/STOP                          # 사이클 끝에서 정상 종료
```

`runs/*/*.sh`는 원래 서버의 GPU 5번 기준 스크립트입니다. 쓰기 전에 GPU 번호를 확인하세요.

## 저장소에 없는 큰 입력

용량 때문에 뺐습니다. 원래 서버에서는 `n-core-guide/runs/`에 있습니다.

| 파일 | 크기 | 만드는 방법 |
|---|---|---|
| `runs/split/guide.npz` | 1.2 GB | `split_prep.py` 후 RL 시작 때 자동 |
| `runs/split/guide_zonal.npz` | 1.2 GB | `split_prep_zonal.py` 후 자동 |
| `runs/split/guide_season.npz` | 3.1 GB | `split_prep_season.py` → `season_merge.py` |
| `runs/split/eps_states.pkl` | 166 MB | RL 시작 때 자동 |
| `runs/chaos_toy/core_day1.npz` | 1.0 GB | `core_data.py` (`rl_eq.py mode=prep`에만 필요) |
| `runs/memform/states_*.pkl` | 324 MB | `mem_states.py` (`memory_form.py`에만 필요) |
| ERA5 1.5° (`data/`, `NCORE_SIX`) | - | 별도 준비 |

## 알려진 문제

- `tests/test_dino_reward.py`는 실패합니다(원래 n-core-guide에서도 같음). bare 코어의 1일 T850 오차가 기후값의 1.057배라서 `R.base[0] < 1.0` 조건에 걸립니다.
- 118일 시험을 통과하는 방정식이 드뭅니다 (9사이클까지 2개 통과, 103개 탈락).
