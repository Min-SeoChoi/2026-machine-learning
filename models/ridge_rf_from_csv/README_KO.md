# 원본 CSV부터 실행하는 Ridge–RF 비교

이 패키지는 이전 ZIP의 전처리 배열을 학습·시험 입력으로 사용하지 않습니다.
사용자가 보유한 원본 `__flight_data.csv`, `__labels.csv`, `__metadata.json`을 읽고,
전처리 → Ridge 학습·검증 → 모델 고정 → 시험 → 기존 RF 비교를 수행합니다.
원본 수집 ZIP도 압축을 풀지 않고 읽을 수 있습니다.

RF는 기존 학습 모델을 그대로 사용합니다. RF 가중치와 임계값은 바꾸지 않지만,
36개 입력 특징과 모든 예측은 이번 실행에서 다시 계산합니다.

## 1. 필요한 데이터

- 정상·단일고장 원본 728회: 호버링/8자 × 정상 및 단일 6종 × 각 52회.
- 이중고장 원본 720회: 호버링/8자 × 15조합 × 각 24회.
- 매 비행의 위 CSV 2개와 JSON 1개가 모두 필요합니다.
- 기존 감사에서 확인한 원본과 같은 파일이어야 합니다. 원본 SHA256을 검사합니다.
- 파일을 둔 상위 폴더를 `--data-root`로 지정하면 하위 폴더와 ZIP을 찾습니다.
  이전 컴퓨터의 절대 경로나 ZIP 이름은 필요하지 않고, 내부 원본 파일명은 유지해야 합니다.
- 압축을 푼 파일과 ZIP이 함께 있으면 압축을 푼 파일을 우선합니다.
  동일 비행의 압축 해제본이 둘 이상이거나 ZIP 사본이 여러 개라면 모호성을 보고하고 중단합니다.
- 이 실행 도구는 기존 1,448회 자료를 동일 분할로 재현하는 용도입니다.
  새로운 비행 집합에는 분할·감사 파일을 새로 설계해야 하며, 기존 명세의 해시 검사를 끄면 안 됩니다.

## 2. Windows CMD에서 실행

ZIP을 다운로드 폴더에 저장한 뒤 **명령 프롬프트(CMD)**에서 실행합니다.
Python 3.12가 설치되어 있어야 합니다.

```bat
cd /d "%USERPROFILE%\Downloads"
powershell -NoProfile -Command "Expand-Archive -LiteralPath 'ridge_rf_from_csv_windows.zip' -DestinationPath '.'"
cd /d "%USERPROFILE%\Downloads\ridge_rf_from_csv"
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_comparison.py --data-root "%USERPROFILE%\Downloads" --out runs\from_csv_01 --jobs 4
start "" "runs\from_csv_01\report.html"
```

`--data-root`는 **원본을 실제로 보관한 위치**로 바꿔 주세요. 전처리 NPZ가 있는 폴더만으로는 실행되지 않습니다.
정상·단일과 이중 자료가 서로 다른 위치라면 다음과 같이 두 번 지정합니다.

```bat
.venv\Scripts\python.exe run_comparison.py --data-root "D:\hex_fault_data" --data-root "D:\hex_fault_data_double" --out runs\from_csv_02 --jobs 4
```

설치가 끝났다면 간단히 아래 BAT를 사용할 수도 있습니다.

```bat
run_from_csv.bat --data-root "D:\hex_fault_data" --data-root "D:\hex_fault_data_double" --jobs 4
```

`--out`을 생략하면 `runs\날짜_시간`에 저장합니다.
이미 존재하는 결과 폴더는 덮어쓰지 않습니다. 재실행할 때 새 이름을 쓰거나 `--out`을 생략하세요.
원본 파일은 변경하지 않으며, 실행 중 생성되는 데이터·모델·예측은 결과 폴더에 저장합니다.

## 3. Ubuntu에서 실행

```bash
cd ~/Downloads/ridge_rf_from_csv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_comparison.py \
  --data-root /home/minseo/ros2_ws/hex_fault_data \
  --data-root /home/minseo/ros2_ws/hex_fault_data_double \
  --out runs/from_csv_01 --jobs 4
xdg-open runs/from_csv_01/report.html
```

Python 3.11 이상을 요구하며 검증 환경은 Python 3.12입니다.

## 4. 분할 및 처리 순서

| 구분 | 비행 수 | 용도 |
|---|---:|---|
| 정상·단일 학습 | 504 | 회귀계수·표준화·잔차 척도 학습 |
| 정상·단일 검증 | 112 | 특징군, 평균 구간, 정규화 강도 선택 |
| 정상·단일 별도 시험 | 112 | 학습·선택에 사용하지 않음 |
| 이중고장 시험 | 720 | 모델 고정 후 평가에만 사용 |

기존 감사 분할을 보존합니다. 각 기동·조건·phase의 13회 비행을 seed 42 해시 순서로
9/2/2회로 나눕니다. 같은 비행의 윈도우가 학습과 시험에 섞이지 않습니다.

1. 정상·단일 학습/검증 616회의 원본 해시, 메타데이터, 센서 유효성, 시간축, 라벨을 검사합니다.
2. 100/200 Hz 원본을 기존 규칙대로 100 Hz로 변환합니다. 기존 200 Hz 변환은 매 2행 선택 방식이며 그대로 보존했습니다.
3. 원본 샘플 시간축에서 0.5초 창과 0.1초 간격의 출력 시점을 다시 만듭니다.
   Ridge의 0.1/0.2/0.5초 후보 평균과 RF의 평균·표준편차·변화량을 계산합니다.
4. 정상·단일 자료만으로 24개 Ridge 후보를 학습·선택하고 코드·모델 해시를 고정합니다.
5. 그 후에만 별도 정상·단일 112회와 이중 720회의 CSV 내용을 읽고 같은 절차로 전처리합니다.
6. 두 모델이 동일한 출력 시점/라벨을 공유하도록 예측하여 비교 보고서를 만듭니다.

학습 전에 원본 위치를 찾기 위해 ZIP 내부 **파일명 목록**을 읽을 수 있으나,
이중고장 CSV/JSON 내용은 모델 고정 이후에만 읽습니다.
이중고장의 라벨·고장 개수·발생 시각은 평가 구간 및 정답 확인에만 사용합니다.
진단 함수에는 센서·모터 명령만 들어가며 실제 고장 개수나 라벨은 전달하지 않습니다.

전처리 중 파일 누락·중복·해시 불일치·시간축 이상·유효하지 않은 센서/라벨이 발견되면
해당 비행을 조용히 제외하지 않고 중단합니다. `run.log`와
`results/source_inventory_errors.csv`, `source_raw_error.json` 또는 대응 `test_...` 파일을 확인하세요.

## 5. 주요 결과 파일

- `report.html`: 결과표·그래프·지연·오경보·검증 내용.
- `results/comparison_percent.csv`: RF와 Ridge의 정확한 모터 집합 식별률(%).
- `results/comparison.csv`: motor-wise macro-F1 및 정상 오경보 포함.
- `results/pair_results.csv`: 15개 조합별 결과.
- `results/predictions_RF.csv.gz`, `predictions_Ridge.csv.gz`: 새로 계산한 예측.
- `results/latency_trials.csv`: 비행별 최초 정확 식별 시각과 실패 여부.
- `results/source_raw_audit.csv`, `test_raw_audit.csv`: 실제 읽은 원본 해시/검사 결과.
- `results/source_raw_locations.csv`, `test_raw_locations.csv`: 원본 경로 또는 ZIP 내부 경로.
- `data/*_window_origins.csv.gz`: 재생성한 윈도우 시간과 평가 기준 시각.
- `models/selected_model.json`: 이번 실행에서 학습한 Ridge 모델.
- `figures/`: Matplotlib PNG/SVG.
- `RUN_COMPLETE.json`: 전체 실행 완료 및 원본 재전처리 여부.

결과 폴더의 `data/*.npz`는 **이번 실행에서 원본으로 새로 만든 중간 산출물**입니다.
배포 ZIP에는 학습·시험 특징 배열이나 이전 예측 배열이 없습니다.
`reference/expected_reproduction.json`은 이전 실행의 배열·출력 **해시만** 담고 있으며,
학습·추론을 끝낸 후 재현 여부를 보고하는 데만 사용합니다. 플랫폼에 따른 미세한
부동소수점 차이로 배열 해시가 달라도 실제 예측과 수치 차이를 별도로 확인해야 합니다.

## 6. 비교 해석

- 원본 재전처리는 데이터 계보와 재현성을 확인하는 절차이며, 그 자체로 데이터 누수 방지를 보장하지는 않습니다.
  비행 단위 분할, 학습 집합만의 표준화, 검증만의 설정 선택, 시험 전 모델 고정을 함께 적용합니다.
- 기존 RF는 36개 특징/0.5초 구간을 유지합니다. Ridge에는 각가속도·자세·속도가 추가되며 평균 구간도 다릅니다.
  따라서 같은 입력으로 알고리즘만 바꾼 비교는 아닙니다.
- Ridge에 SDF 수치 파라미터는 사용하지 않습니다. 모터 기여의 가산성·완전고장·최대 두 고장이라는 가정은 사용합니다.
- 이중 자료는 이번 학습·검증에는 사용하지 않지만, 앞선 분석에서 확인한 자료이므로 새 블라인드 시험은 아닙니다.
- 대칭 조합 전체 평균과 1+2, 3+4, 5+6의 개별 성능을 함께 확인하세요.

전처리 입력 검사 4개와 Ridge 추론 검사 5개를 실행 과정에서 검사합니다.
시험 결과는 재학습된 모델의 출력으로 계산되며, 이전 결과 수치를 보고서에 복사하지 않습니다.
