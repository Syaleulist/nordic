# Nordic — Hybrid Boss AI

**스타일벡터와 강화학습 정책망을 결합한 하이브리드 보스 AI 시스템**

> 전공종합설계 최종보고서 정리 (2026)

![Engine](https://img.shields.io/badge/Engine-Unreal%20Engine%205-black)
![RL](https://img.shields.io/badge/RL-SB3%20PPO-orange)
![Runtime](https://img.shields.io/badge/Runtime-ONNX%20%2F%20UE%20NNE-blue)
![IPC](https://img.shields.io/badge/IPC-Windows%20Shared%20Memory-green)

---

## 📌 Overview

Unreal Engine 5 기반 1대1 보스전에서 플레이어와 보스의 전투 상태를 실시간으로 수집해 **17차원 Observation**으로 만들고, Python에서 **PPO 정책망**을 학습한 뒤 **ONNX로 변환해 Unreal NNE Runtime에서 추론**합니다.

처음에는 PPO 모델이 보스 행동을 직접 고르는 구조를 목표로 했습니다. 그런데 단독 RL 정책은 공격거리 밖 공격, 같은 행동 반복, 무효 패리 같은 불안정한 행동을 보였습니다. 그래서 최종 구조에서는 정책망 출력을 **행동 선호도 제안**으로만 쓰고, 실제 행동은 룰 기반 계층이 결정합니다.

```
Final Action = Filter( RuleScore + StyleCorrection + RLSuggestionBonus + ImmediateCorrection + AntiRepeatCorrection )
```

| 구분 | 내용 |
| :-- | :-- |
| 개발 엔진 | Unreal Engine 5 (C++, Blueprint, HLSL) |
| 학습 환경 | Python, Stable-Baselines3 PPO, PyTorch |
| 런타임 추론 | ONNX, Unreal NNE Runtime (ORT CPU) |
| 통신 | Windows Named Shared Memory (State / Frame / Action) |
| 최종 제어 | Rule-Based Combat FSM + Style Vector + RL/NNE Policy Suggestion |

---

## 🏗 Architecture

![System Architecture](docs/images/system-architecture.jpg)

| 계층 | 주요 모듈 | 역할 |
| :-- | :-- | :-- |
| 게임 | `ANordicCharacter`, `AEnemyCharacter` | 전투 로직, 입력, 보스 행동 실행 |
| 데이터 | `BuildObservation`, Segment, Style Vector | 전투 상태를 모델 입력으로 정제 |
| IPC | `FSharedStateIPC`, `FSharedFrameIPC`, `FSharedActionIPC` | UE ↔ Python 데이터 전달 |
| 학습 | `main_agent`, `RewardCalculator`, `PPOTrainer` | Transition 누적, PPO 학습 |
| 모델 | `ModelManager`, `PPOPolicyExportWrapper` | 체크포인트 저장, ONNX export |
| 추론 | NNE Runtime, `ANNETestActor`, NNE Monitor | UE 내부 정책망 실행 |
| 제어 | Hybrid Selector, `FilterPolicyAction` | 최종 행동 결정, 안정화 |

<details>
<summary>하드웨어 / 소프트웨어 구성도</summary>

![Hardware](docs/images/hardware.jpg)
![Software](docs/images/software.jpg)

</details>

<details>
<summary>유스케이스 / 클래스 / 시퀀스 다이어그램</summary>

![Use Case](docs/images/usecase.jpg)
![Class Diagram](docs/images/class-diagram.jpg)
![Sequence Diagram](docs/images/sequence-diagram.jpg)

</details>

---

## 🧮 Observation (17-dim)

| Index | 이름 | 정규화 |
| :--: | :-- | :-- |
| 0 | BossHPNorm | CurrentHP / MaxHP |
| 1 | PlayerHPNorm | PlayerHP / PlayerMaxHP |
| 2–3 | BossX/YNorm | (V − Min) / (Max − Min) |
| 4–5 | PlayerX/YNorm | (V − Min) / (Max − Min) |
| 6 | DistanceNorm | Dist2D / MaxDistance |
| 7 | PlayerActionNorm | ActionCode / 4 |
| 8 | SegmentTypeNorm | ActiveSegmentAction / 4 |
| 9 | SegmentAgeNorm | Duration / 10 s |
| 10 | SegmentFrameNorm | FrameCount / 600 |
| 11 | SegmentIdNorm | (Id % 1000) / 1000 |
| 12 | Aggression | AttackTime / Window |
| 13 | ParryTendency | ParryTime / Window |
| 14 | Pressure | CloseRangeTime (≤ 300 UU) / Window |
| 15 | ComboTendency | ComboChainCount / 5 |
| 16 | Waiting | WaitingTime (> 300 UU, 공격·패리 없음) / Window |

- 0–7 기본 전투 상태, 8–11 Segment Metadata, 12–16 Style Vector
- 모든 값은 `clamp(·, 0, 1)`
- Style Vector는 `FPlayerStyleAnalyzer`가 매 Tick 갱신합니다 (5초 윈도우, 콤보 간격 0.8초).

### Action Space

| ID | 보스 행동 | 플레이어 Action Code |
| :--: | :-- | :-- |
| 0 | Idle | Idle |
| 1 | Chase / Move | Attack |
| 2 | BackStep | Parry |
| 3 | Attack | Dodge / Hit |
| 4 | Parry | Move |

---

## 🎯 Reward

```
R_t = R_damage + R_terminal + R_distance + R_response + R_followup + R_style + P_repeat + P_invalid + P_time
```

| 항목 | 값 | 항목 | 값 |
| :-- | --: | :-- | --: |
| player_dmg_scale | 2.1 | invalid_parry_penalty | −0.08 |
| boss_dmg_scale | −1.5 | consecutive_parry_penalty | −0.12 |
| kill_player_bonus | 10.0 | consecutive_backstep_penalty | −0.15 |
| boss_die_penalty | −10.0 | consecutive_attack_penalty | −0.08 |
| time_penalty | −0.001 / step | parry_vs_attack_reward | 0.14 |
| approach_action_reward | 0.03 | counter_after_player_attack_reward | 0.16 |
| approach_progress_reward | 0.02 | attack_after_parry_reward | 0.12 |
| out_of_range_combat_penalty | −0.05 | backstep_reengage_reward | 0.06 |

## ⚙️ PPO

| 항목 | 값 | 항목 | 값 |
| :-- | :-- | :-- | :-- |
| policy | MlpPolicy | net_arch | [64, 64] |
| learning_rate | 3e-4 | batch_size | 64 |
| gamma | 0.99 | gae_lambda | 0.95 |
| clip_range | 0.2 | ent_coef | 0.01 |
| vf_coef | 0.5 | max_grad_norm | 0.5 |
| n_epochs | 4 | train_every_episodes | 5 |

## 🔁 ONNX / NNE

- `PPOPolicyExportWrapper`: SB3 PPO에서 distribution 생성을 빼고 `mlp_extractor + action_net`만 연결해 action logits를 반환
- 입력 `float32[1,17]` → 출력 logits `float32[1,5]`
- UE: `NNEModelData` → `NNERuntimeORTCpu` → `IModelInstanceCPU::RunSync`
- 출력 텐서가 여러 개면 이름에 `logits` / `policy` / `action`이 있는 것을 우선 선택
- 안정화 softmax 후 `NNEPolicyLogits[5]`, `NNEPolicyProbs[5]`를 SharedStateIPC에 기록

## 🔗 Shared Memory IPC

| 구분 | Mapping Name | 내용 |
| :-- | :-- | :-- |
| State | `Local\NordicBossState_v1` | 17-dim obs, EpisodeId, StepId, Done, PlayerAction, NNE payload |
| Frame | `Local\NordicBossFrame_v1` | 보스 시점 84×84 RGBA |
| Action | `Local\NordicBossAction_v1` | Python이 고른 Action ID |

쓰기 순서는 `Ready=0 → 데이터 복사 → 헤더 갱신 → Ready=1`입니다. 갱신 중인 데이터를 reader가 읽지 않게 합니다.

## 🤖 Training AutoPlayer

| 모드 | 동작 |
| :-- | :-- |
| Aggressive | 공격거리(약 92%)까지 접근 후 일정 간격 공격 |
| Parry | Patrol → EnterBossAttackRange → ParryDuringBossAttack → CounterAttack |
| Roaming | BaitAttack → RetreatWhileBossAttacks → CounterRush |
| Mixed | 보스 HP 진행도에 따라 공격형 → 패리형 → 로밍형 |

에피소드 스케줄(10개 단위): 1–2 Aggressive · 3–4 Parry · 5–7 Roaming · 8–10 Mixed

---

## 🖥 Monitoring

| 학습 화면 | Segment Dashboard | Policy Monitor |
| :--: | :--: | :--: |
| ![](docs/images/training-screen.jpg) | ![](docs/images/segment-dashboard.jpg) | ![](docs/images/policy-monitor.jpg) |

<details>
<summary>화면 흐름도</summary>

![Screen Flow](docs/images/screen-flow.jpg)

</details>

---

## ✅ Results

| 영역 | 결과 |
| :-- | :-- |
| UE 전투 시스템 | 플레이어/보스 공격·패리·추적·백스텝·HP 정상 |
| 17-dim Observation | SharedStateIPC 기록 및 Python 수신 확인 |
| PPO 학습 | reward 계산, 정책망 업데이트, checkpoint 저장 |
| ONNX / NNE | UE 내부 추론, logits/probs 출력 |
| Hybrid AI | 룰·스타일·RL 제안 결합 후 필터링 실행 |
| AutoPlayer | 4개 모드 자동 전투 데이터 생성 |
| 그래픽 입력 학습 | FrameIPC 구조까지 구현, 정책 입력으로는 미사용 (**부분 달성**) |

### AI 모드 비교

| 모드 | 장점 | 한계 |
| :-- | :-- | :-- |
| Raw Rule | 안정적, 예측 가능 | 플레이어 성향 반응 부족 |
| Rule + Style | 플레이어 성향 반영 | 학습 결과 미사용 |
| **Rule + Style + NNE** | 학습 결과와 안정성 결합 | 블렌딩 계수·필터 조정 필요 |
| External RL | 학습 루프 검증에 유리 | 실시간 안정성 낮을 수 있음 |
| NNE Direct | 정책망 출력 검증에 유리 | 필터 없으면 불안정 |

### 구현 중 문제와 해결

| 문제 | 해결 |
| :-- | :-- |
| RL 단독 제어 불안정 | Rule-Based FSM + Hybrid 구조 |
| 특정 행동 반복 | 연속 Parry/BackStep/Attack penalty |
| 공격거리 밖 공격 | `FilterPolicyAction` 거리 차단 |
| 무효 패리 반복 | invalid / consecutive parry penalty |
| 사람 플레이 데이터 부족 | Training AutoPlayer |
| 매 Tick 추론 시 행동 떨림 | DecisionInterval, 이벤트 기반 판단, Commit Layer |
| NNE 출력 해석 | PolicyOutputIndex 탐색, softmax 후처리 |
| 모델 교체 관리 | ModelManager에서 zip / onnx 분리 관리 |

---

## 🚀 Roadmap

- Observation 확장: 쿨타임, 애니메이션 진행률, 히트박스, 타일 상태
- Style Vector: 단기·장기 스타일 분리
- Hybrid Selector: 확률분포 전체를 쓰는 블렌딩, 상태별 계수
- AutoPlayer: 무작위성, 실수, 지연 반응 추가
- Frame IPC 기반 CNN / 멀티모달 정책
- 전장 통제 패턴: 타일, 코어빔, 전기장, 장판

## 📚 References

- Stable-Baselines3 Documentation, Proximal Policy Optimization (PPO)
- PyTorch Documentation, `torch.onnx` export
- ONNX Documentation, Open Neural Network Exchange
- Unreal Engine Documentation, Neural Network Engine (NNE)
- Gymnasium Documentation, `spaces.Box`, `spaces.Discrete`
- NC Research Blog, MMORPG 시뮬레이터 개발부터 서비스 배포까지
- NC Research Blog, MMORPG에서 유저와 함께 플레이하는 AI 용병 만들기
