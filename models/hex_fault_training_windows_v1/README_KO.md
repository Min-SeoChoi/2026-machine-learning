# 정상·단일 고장만 사용하는 LR / RBF SVM / RF 학습·검증

이 패키지는 사용자 컴퓨터의 데이터로 실행하는 새 실험입니다. 과거 LR/MLP 모델이나 77.29% 결과를 재사용하지 않습니다.
이중 고장 시험 및 실시간 지연 측정은 이 패키지의 실행 범위에 포함되지 않습니다.

## 빠른 실행 (Windows CMD, 64-bit Python 3.10–3.13)

CPU 전용이며 WSL, CUDA, GPU 라이브러리가 필요하지 않습니다.
ZIP을 다운로드 폴더에 저장한 후 압축 해제하세요. 폴더 이름은 `hex_fault_training_windows_v1`입니다.
Windows 탐색기의 ‘모두 압축 풀기’가 같은 이름의 바깥 폴더를 추가했다면, 배치 파일이 보이는 실제 폴더에서 CMD를 열어야 합니다.

데이터가 `C:\Users\david\Downloads`에 있을 때 **명령 프롬프트(CMD)** 에서:

```bat
cd /d "%USERPROFILE%\Downloads\hex_fault_training_windows_v1"
call setup_windows.bat
call run_training.bat --data-root "%USERPROFILE%\Downloads" --jobs 4
```

`setup_windows.bat`는 설치된 64-bit Python 3.12/3.11/3.10/3.13을 찾아 전용 `.venv`를 만듭니다.
Python을 찾지 못하면 64-bit Python 3.12 및 Python Launcher를 설치한 후 다시 실행하세요.
기존 Python/PyTorch 환경을 사용하거나 변경하지 않습니다. 패키지 설치에는 인터넷이 필요합니다.

Downloads 대신 download, 다른 드라이브 또는 다른 폴더를 사용한다면 두 경로를 실제 위치로 바꾸세요.
`--data-root`를 생략하면 패키지 상위 폴더와 일반적인 다운로드 경로에서 데이터 폴더를 찾습니다.
원본 데이터는 변경하지 않습니다. Windows의 긴 원본 경로 및 UTF-8/한글 경로 처리를 추가했습니다.

## 데이터 구조와 검증

`--data-root` 바로 아래의 `hover`, `figure8`만 읽습니다. 이 폴더 안의 trial 폴더 깊이는 자유입니다.
각 trial에는 원래 이름의 `__metadata.json`, `__flight_data.csv`, `__labels.csv`가 함께 있어야 합니다.
metadata가 지정한 파일 이름의 마지막 부분을 사용하므로 예전 컴퓨터의 절대경로가 남아 있어도 됩니다.
raw.jsonl/events.csv/fault_status.csv는 필요하지 않습니다. ZIP 파일 안의 데이터는 먼저 압축 해제하세요.

정상 조건 이름은 metadata의 `healthy`, 단일 고장은 `motor_1`~`motor_6`입니다.
각 기동·조건의 trial_index는 0~51, 각 주입 phase 1~4는 13회씩 필요합니다.
중복, 실패 trial, 누락 파일, 무효 label, 시간 역행, 데이터 공백을 발견하면 정지하고 오류 CSV를 저장합니다.
원하는 개수를 맞추기 위해 실패 trial을 자동 삭제하거나 대체하지 않습니다.

## 고정 프로토콜

| 항목 | 설정 |
|---|---|
| 원본 구성 | 2기동 × 7조건 × 52회 = 728 trials |
| 분할 | 학습 504 / 검증 112 / 보류된 정상·단일 시험 112 |
| 구간별 분할 | 기동×조건×phase마다 9/2/2, seed 42 SHA256 순위 |
| 이중 고장 | 폴더 탐색, 학습, 검증, 설정 선택 모두 제외 |
| 실제 입력 | motor_command_1~6, rate_body_rad_s_x/y/z, acc_body_m_s2_x/y/z |
| 특징 | 신호별 mean/std(ddof=0)/delta(last-first), 총 36개 |
| 시간 범위 | 실제 고장 시각 기준 [-1,2)초; 정상은 예정 시각 기준 |
| 입력 주기 | 동기화 CSV 100 Hz; 균일한 200 Hz CSV는 과거 샘플 선택으로 2:1 축소 |
| 윈도우 | 50샘플, 10샘플(0.1초) 이동, 보통 trial당 25~26개 |
| 이동 시계 | CSV 시작 행 기준. 고장 발생 시각에 리셋하지 않음 |
| 윈도우 허용 | 50개 샘플 모두 [-1,2)초 안에 존재 |
| 정답 | 윈도우 마지막 샘플 시점의 6개 모터 상태 |
| 전환 윈도우 | 포함; 정상과 고장 샘플이 섞여도 제외하지 않음 |
| 품질 | 필요한 토픽 fresh/received, age ≤ 0.2초, 미래 값 없음, 분석 구간 고도 ≥ 0.5m |
| 표준화 | LR/SVM의 StandardScaler를 train만으로 fit. RF는 원래 특징 단위 |
| 분류 방식 | 알고리즘마다 독립적인 이진 분류기 6개. RF도 모터마다 별도 forest |
| 임계값 | LR/RF ≥ 0.5, SVM decision score ≥ 0.0. 고장 개수 강제하지 않음 |

고도·시각·freshness·phase·condition·고장 주입 정보는 검사/분할/정답 생성용이며 36개 입력에 포함하지 않습니다.
0.5초 윈도우의 50개 관측 시각은 0.49초 간격에 걸쳐 있습니다. 미래 샘플은 사용하지 않습니다.
보류된 112회는 목록/metadata 수준에서만 확인하며 flight/labels CSV 내용은 읽지 않습니다.

## 하이퍼파라미터 선택

| 모델 | 고정 | 후보 |
|---|---|---|
| LR | L2, lbfgs, max_iter=3000, tol=1e-4 | C=0.01,0.1,1,10 |
| RBF SVM | RBF, probability=False, tol=1e-3 | C=0.1,1,10; gamma=scale,0.01,0.1 |
| RF | 모터당 300 trees, max_features=sqrt, bootstrap=True, seed42 | max_depth=8,None; min_samples_leaf=10,5,1 |

모든 모델에서 class_weight=None/balanced를 비교합니다.
LR 8개 + SVM 18개 + RF 12개 = **38개 후보 설정**이며, 발표상 비교 대상은 **3개 알고리즘**입니다.
각 후보는 6개 모터 분류기를 학습합니다. 알고리즘별 하이퍼파라미터 한 묶음을 6개 모터에 공통 적용합니다.
balanced의 숫자는 각 모터의 train label 빈도로 계산합니다. 학습 가중치와 규제 강도는 다른 개념입니다.

선택 규칙:

1. hover/figure8 각각에서 정상 윈도우의 any-fault FPR가 1% 이하인 후보를 우선합니다.
2. 그중 6개 모터 macro-F1 최대, 동률이면 완전 식별 정확도 최대, 다음은 낮은 최대 기동 FPR, 마지막은 후보 순서입니다.
3. 해당 알고리즘의 모든 후보가 FPR 목표에 실패하면 최소 FPR 후보를 진단용으로 저장하되 보고서에 목표 미달을 명시합니다. 임계값을 자동 변경하지 않습니다.
4. 수렴 경고가 난 후보는 선택하지 않습니다. 모든 후보가 수렴에 실패하면 정지합니다.
5. 모델 선택 후 train+validation이나 전체728로 재학습하지 않습니다. 선택된 train-only 모델을 그대로 저장합니다.

## 결과 확인

진행 중 후보 번호/38, 검증 점수, 학습 소요 시간이 터미널에 표시됩니다.
기본 결과 폴더는 패키지 아래 `runs/실행시각`입니다.

```bat
call open_report.bat
```

| 파일 | 용도 |
|---|---|
| report.html | 세 모델의 검증 성능과 선택 설정 |
| validation_summary.csv | 전체/호버링/8자 검증 성능 |
| search_results.csv | 모든 후보의 성능, 수렴 여부, fit 시간 |
| selected_parameters.json | 선택한 하이퍼파라미터와 목표 충족 여부 |
| split_manifest.csv | 728회 전체의 고정 trial 분할 |
| features_train_validation.csv | 36개 특징, 정답, window 시각 (train/val만) |
| validation_predictions_*.csv | 검증 윈도우별 출력과 정답 |
| effective_class_weights.csv | 모터별 클래스 수와 적용된 가중치 |
| LR_coefficients.csv | 표준화된 특징에 대한 LR 학습 계수 |
| RF_feature_importances.csv | RF 불순도 기반 중요도; 인과적 중요도로 해석하지 않음 |
| models/LR.joblib, RBF_SVM.joblib, RF.joblib | train-only로 학습한 선택 모델 |
| model_lock.json | 모델·특징·분할 해시, 시험 미실행 기록 |
| review_results.zip | 결과 검토용 묶음. 원본 데이터/모델/대형 특징 CSV 제외 |

검증 macro-F1은 각 모터의 양성(고장) F1의 평균입니다.
완전 식별 정확도는 윈도우마다 6개 bit가 모두 맞은 비율이며, 한 번이라도 맞으면 성공으로 세지 않습니다.
정상 오경보율은 y가 모두0인 윈도우에서 하나 이상의 모터를 고장으로 예측한 비율입니다.
정상 trial뿐 아니라 단일 고장 trial의 고장 전 윈도우도 정상 오경보율 계산에 포함합니다.
검증 점수는 모델 선택에도 사용했으므로 독립 시험 성능으로 발표하지 마세요.

## 중단 후 이어서 실행

패키지 폴더의 CMD에서:

```bat
chcp 65001
set /p HEX_RUN_DIR=<latest_run.txt
call run_training.bat --data-root "%USERPROFILE%\Downloads" --out "%HEX_RUN_DIR%" --resume --jobs 4
```

재개 시 원본 metadata/CSV 해시, 분할, 코드, 설정, 패키지 버전을 다시 확인합니다.
전처리는 원본 무결성 확인을 위해 다시 수행하고, 이미 완료된 학습 후보는 체크포인트에서 재사용합니다.
코드/데이터/설정이 변경되었으면 새 결과 폴더로 실행해야 합니다.
Linux용 이전 패키지에서 만든 결과 폴더를 이 Windows 패키지로 이어서 사용하지 마세요.
메모리가 부족하면 `--jobs 2` 또는 `--jobs 1`로 실행하세요.

데이터 검사만 먼저 하려면 `call run_training.bat --data-root "%USERPROFILE%\Downloads" --audit-only`를 사용하세요.
검사 통과 후 같은 결과 폴더로 `--resume` 실행하면 학습이 시작됩니다.

## 추론 연결과 확인 범위

`inference.py`의 `predict_latest_window`는 최근 50×12 샘플을 받아 6개 출력 점수와 bit를 반환합니다.
실제 시스템에서는 센서 freshness/시간 정렬을 확인하며 100 Hz 버퍼를 관리해야 합니다.
추론 갱신 목표는 0.01초지만, 이 패키지는 ROS 연결이나 하드웨어 처리시간을 측정하지 않습니다.
일정 시간 정답을 유지하는 확정 규칙도 이 helper에는 적용하지 않습니다.

자동 확인:

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

테스트는 trial 분할 누출 방지, 전환 label, 미래 데이터 차단, 100/200 Hz 처리, source-test 미사용,
스케일러 train-only 학습, 모델 저장/복원 등을 확인합니다. 테스트용 합성 데이터의 점수는 연구 결과가 아닙니다.
