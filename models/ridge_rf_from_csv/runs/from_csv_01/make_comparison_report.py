"""Two-model comparison report generated exclusively from this run's outputs."""
from pathlib import Path
import argparse
import base64
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'RF':'#345f84','Ridge':'#b57430'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':16,'axes.labelsize':13,
                    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                    'figure.facecolor':'white','svg.fonttype':'none'})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args();run=args.run.resolve()
    figures=run/'figures';figures.mkdir(exist_ok=True)
    data=pd.read_csv(run/'results/comparison.csv');pairs=pd.read_csv(run/'results/pair_results.csv')
    latency=pd.read_csv(run/'results/latency_trials.csv');check=json.loads((run/'results/comparison_verification.json').read_text())
    model=json.loads((run/'models/selected_model.json').read_text());source=pd.read_csv(run/'results/validation_candidates.csv')
    names=['normal_single','all_double','opposite3','other12'];labels=['Normal + single','All double pairs','Opposite 3 pairs','Other 12 pairs']
    fig,ax=plt.subplots(figsize=(10.5,4.9),layout='constrained');x=np.arange(4);width=.31
    for i,name in enumerate(['RF','Ridge']):
        vals=[data.loc[(data.model==name)&(data.scope==scope),'exact_set_accuracy'].iloc[0]*100 for scope in names]
        bars=ax.bar(x+(i-.5)*width,vals,width,color=COLORS[name],label='Original RF' if name=='RF' else 'Learned Ridge')
        for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+1.3,f'{value:.2f}',ha='center',va='bottom',fontsize=10)
    ax.set_xticks(x,labels);ax.set_ylim(0,116);ax.set_yticks(np.arange(0,101,20));ax.set_ylabel('Exact motor-set accuracy (%)')
    ax.set_title('RF vs learned motor-response regression',pad=14);ax.legend(ncols=2,frameon=False,loc='upper center');ax.grid(axis='y',alpha=.12)
    for ext in ['png','svg']:fig.savefig(figures/f'comparison.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained');opposite=['motors_1_2','motors_3_4','motors_5_6'];x=np.arange(3)
    for i,name in enumerate(['RF','Ridge']):
        vals=[pairs.loc[(pairs.model==name)&(pairs.scope==scope),'exact_set_accuracy'].iloc[0]*100 for scope in opposite]
        bars=ax.bar(x+(i-.5)*width,vals,width,color=COLORS[name],label='Original RF' if name=='RF' else 'Learned Ridge')
        for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+1.3,f'{value:.2f}',ha='center',va='bottom',fontsize=11)
    ax.set_xticks(x,['Motors 1 + 2','Motors 3 + 4','Motors 5 + 6']);ax.set_ylim(0,116);ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel('Exact motor-set accuracy (%)');ax.set_title('Opposite motor pairs',pad=14);ax.legend(ncols=2,frameon=False,loc='upper center');ax.grid(axis='y',alpha=.12)
    for ext in ['png','svg']:fig.savefig(figures/f'opposite_pairs.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    def img(name):return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode((figures/name).read_bytes()).decode()+'">'
    tab=data[data.scope.isin(names)].pivot(index='scope',columns='model',values='exact_set_accuracy').reindex(names)[['RF','Ridge']]*100
    tab.index=['정상·단일고장','전체 이중고장','대칭 3조합','기타 12조합'];tab=tab.map(lambda v:f'{v:.2f}%').reset_index(names='시험 구분')
    lt=[]
    for (name,dataset),g in latency.groupby(['model','dataset']):
        good=g[g.ever_exact];lt.append({'모델':name,'시험':dataset,'비행 수':len(g),'2초 내 1회 이상 정확':int(g.ever_exact.sum()),
            '0.5초 내 정확':int(g.exact_within_0_5s.sum()),'실패':int((~g.ever_exact).sum()),
            '성공 비행 지연 중앙값(ms)':round(1000*good.first_exact_s.median(),1) if len(good) else None})
    ltd=pd.DataFrame(lt);ltd.to_csv(run/'results/latency_summary.csv',index=False,encoding='utf-8-sig')
    normals=data[data.scope=='normal_all'][['model','normal_windows','false_positive_windows']]
    text=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>RF vs Ridge comparison</title>
<style>body{{max-width:1100px;margin:36px auto;padding:0 24px;font:17px/1.75 system-ui,sans-serif;color:#23384b}}h1{{font-size:32px}}h2{{font-size:23px;margin-top:30px}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:9px 12px;border-bottom:1px solid #dce2e8;text-align:left}}th{{background:#eef2f5}}img{{width:100%;height:auto;margin:18px 0}}.box{{padding:18px 22px;background:#f3f6f8;border-left:5px solid #b57430}}.scroll{{overflow:auto}}</style>
<h1>기존 RF와 모터 기여 학습 Ridge 비교</h1>
<div class="box">이 보고서는 이번 실행에서 새로 계산한 두 모델의 예측으로 생성했다.
사용자 원본 CSV/JSON에서 두 모델의 입력을 이번 실행에 새로 전처리했다. Ridge는 정상·단일고장 입력으로 다시 학습하고 설정을 선택했다. RF는 기존 학습 모델을 불러와 같은 시험 시점에 직접 추론했다. RF를 다시 학습하거나 임계값을 조절하지 않았다.</div>
<h2>시험 결과</h2>{tab.to_html(index=False,border=0)}{img('comparison.png')}
<p>고장 후 0 ≤ t &lt; 2초에서 여섯 모터의 예측 집합이 정답과 완전히 일치하는 윈도우 비율이다.
호버링·8자 기동을 통합하고, 비행당 같은 20개 시점으로 비교했다. 정상·단일 112회(2,240 윈도우), 이중고장 720회(14,400 윈도우)이며 대칭 3조합은 144회(2,880 윈도우)다.</p>
<h2>학습·검증 조건</h2><ul>
<li>Ridge: 정상·단일 504회 학습, 112회 검증. 이중고장으로 특징·시간 구간·정규화 강도를 선택하지 않음.</li>
<li>선택 설정: {model['family']}, {model['window_samples']/100:.1f}초 평균, λ={model['ridge_lambda']}, 회귀 특징 66개. 정상·단일 검증 정확도 {model['selection_validation']['validation_exact']*100:.2f}%.</li>
<li>RF: 제공된 기존 정상·단일 학습 모델, 모터별 이진 분류기 6개, 각 300개 트리, 임계값 0.5. 기존 36개 특징과 0.5초 구간 유지.</li>
<li>사전에 만들어진 특징·정답·예측 배열을 입력으로 사용하지 않았다. 원본 파일 해시를 대조한 뒤 시계열 정렬, 100 Hz 변환, 윈도우 생성, 특징 계산, 라벨 생성을 다시 수행했다.</li>
<li>기존 분할을 보존하고 비행 단위로 분리했다. 이중고장 CSV 내용은 정상·단일 학습과 검증을 마치고 모델을 고정한 후에만 읽었다.</li></ul>
<p>Ridge에는 RF보다 각가속도·자세·속도 입력이 추가되고 시간 구간도 다르므로, 동일 입력에서 알고리즘만 바꾼 비교는 아니다.
SDF 수치 파라미터는 Ridge에 사용하지 않았지만 모터 기여의 가산성·완전고장·최대 두 고장이라는 구조적 가정은 사용한다.</p>
<h2>대칭 조합</h2>{img('opposite_pairs.png')}
<p>대칭 조합의 평균만으로 모든 조합이 해결됐다고 해석하지 않는다. 특히 1+2 조합의 남은 혼동을 별도로 확인한다.
모든 15개 조합 결과는 results/pair_results.csv에 저장했다.</p>
<h2>지연 및 정상 오경보</h2>{ltd.to_html(index=False,border=0)}
<p>지연은 고장 후 첫 정답 출력까지의 시간이다. 연속 유지 조건은 없으며, 실패 비행은 지연 중앙값에 포함하지 않고 별도 집계했다.</p>
{normals.to_html(index=False,border=0)}
<h2>실행 검증</h2><ul>
<li>RF 모델 파일 SHA256: {check['rf_model_sha256']}</li>
<li>원본 파일 해시 및 품질 검사: {check['raw_trials_verified']}회. 원본 위치와 검사 결과는 results/source_raw_locations.csv, source_raw_audit.csv 및 test 파일에 기록했다.</li>
<li>RF 예측 플래그의 이전 실행 해시와 일치: {check['rf_flag_reproduction_exact']}. 이전 특징·예측 배열은 패키지에 포함하지 않았다. 참조 해시는 추론 후 재현 여부를 보고하는 데만 사용했다.</li>
<li>RF 원본 검증 이력 점검: {len(check['rf_raw_validation_checks'])}개 시점. Ridge 검증 이력 점검: 25개 시점 및 단위검사 5개.</li>
<li>Ridge 시험 플래그가 기존 실행과 일치: {check['ridge_flags_match_original_run']}. scikit-learn {check['sklearn']}, NumPy {check['numpy']}, Python {check['python']}.</li></ul>
<p>이 시험 집합은 앞선 분석에서 사용한 자료이며 새 독립 블라인드 시험이 아니다. 부분고장·실기·다른 기체 성능은 이 결과로 확인할 수 없다.</p>
<h2>출력 파일</h2><ul><li>results/comparison_percent.csv: 비교 정확도(%)</li><li>results/comparison.csv: 정확도, motor-wise macro-F1, 오경보</li><li>results/predictions_RF.csv.gz, predictions_Ridge.csv.gz: 시점별 예측</li><li>results/latency_trials.csv: 비행별 최초 정확한 진단 시점</li><li>models/selected_model.json: 이번에 학습한 Ridge 모델</li><li>figures/: Matplotlib PNG/SVG</li><li>run.log: 전체 실행 로그</li></ul>
<h2>정상·단일고장 검증 후보</h2><div class="scroll">{source.to_html(index=False,border=0)}</div></html>'''
    (run/'report.html').write_text(text,encoding='utf-8')
    print('Report:',run/'report.html')

if __name__=='__main__':main()
