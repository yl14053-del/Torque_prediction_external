#!/usr/bin/env python3
"""Aggregate frozen-context interventions and render a standalone report."""

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

SIGNALS = ('motor', 'tool', 'force')
LABELS = ('电机力矩', '工具外力矩', '法兰外力')
UNITS = ('N·m', 'N·m', 'N')
SUBSETS = ('all', 'contact', 'free')
SUBLABELS = ('全部有效帧', '接触段', '非接触段')


def signed_delta(value):
    # Avoid displaying rounding noise as a negative zero.
    return f'{0.0 if abs(value) < .005 else value:+.2f}'


def draw_delta_matrix(ax, values, labels, title, unit, limit, font_size=7.5):
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap('RdBu_r')
    im = ax.imshow(values, cmap=cmap, norm=norm, aspect='equal', origin='upper')
    n = len(labels)
    ax.set(title=title + ' (' + unit + ')', xlabel='Context donor config', ylabel='Task config',
           xticks=np.arange(n), yticks=np.arange(n), xticklabels=labels, yticklabels=labels)
    ax.tick_params(axis='x', labelrotation=90, labelsize=8, length=0, pad=5)
    ax.tick_params(axis='y', labelsize=8, length=0, pad=5)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.3, alpha=.45)
    ax.tick_params(which='minor', bottom=False, left=False)
    for i in range(n):
        for j in range(n):
            rgba = cmap(norm(values[i, j]))
            brightness = .2126*rgba[0] + .7152*rgba[1] + .0722*rgba[2]
            ax.text(j, i, signed_delta(values[i, j]), ha='center', va='center',
                    color='white' if brightness < .48 else '#1e293b', fontsize=font_size,
                    fontweight='bold' if i == j else 'normal')
        ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False, edgecolor='#2c6246',
                               linewidth=1.5, zorder=4))
    for spine in ax.spines.values():
        spine.set_visible(True)
    return im


def delta_table(values, absolute, names, limit, unit):
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit);cmap=plt.get_cmap('RdBu_r')
    labels=['C'+str(int(name.rsplit('_',1)[-1])) for name in names]
    parts=['<div class="matrix-scroll"><table class="delta-matrix"><thead><tr><th>Task ↓ / Context →</th>']
    parts += ['<th>'+name+'</th>' for name in labels]
    parts.append('</tr></thead><tbody>')
    for i,label in enumerate(labels):
        parts.append('<tr><th>'+label+'</th>')
        for j in range(len(labels)):
            rgb=np.array(cmap(norm(values[i,j]))[:3]);color='#ffffff' if rgb @ np.array([.2126,.7152,.0722]) < .48 else '#1e293b'
            background='rgb('+','.join(str(int(round(v*255))) for v in rgb)+')'
            diagonal=';outline:2px solid #2c6246;outline-offset:-2px;font-weight:bold' if i==j else ''
            tooltip=f'{names[i]} ← {names[j]} | MAE {absolute[i,j]:.6f}; correct {absolute[i,i]:.6f}; delta {values[i,j]:+.6f} {unit}'
            parts.append('<td title="'+html.escape(tooltip,quote=True)+'" style="background:'+background+';color:'+color+diagonal+'">'+signed_delta(values[i,j])+'</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div>')
    return ''.join(parts)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result',type=Path);args=parser.parse_args()
    root=args.result;protocol=json.loads((root/'protocol.json').read_text())
    complete=json.loads((root/'completion.json').read_text())
    names=protocol['configs'];n=len(names)
    rows=[json.loads((root/(name+'.json')).read_text()) for name in names]
    assert sum(r['trajectories'] for r in rows)==protocol['trajectories']
    bootstrap=np.random.default_rng(42).integers(0,n,size=(10000,n))
    result=dict(checkpoint=protocol['checkpoint'],checkpoint_epoch=protocol['checkpoint_epoch'],
                configs=n,trajectories=complete['trajectories'],cross_config_predictions=complete['cross_config_predictions'],
                primary_aggregation=protocol['primary_aggregation'],
                bootstrap_note=protocol['paired_bootstrap'],subsets={},per_config={},
                verification=dict(prediction_max_difference=np.max([r['reference_prediction_max_difference'] for r in rows],axis=0).tolist(),
                                  mae_max_difference=max(r['reference_mae_max_difference'] for r in rows),
                                  checkpoint_and_main_sources_unchanged=complete['checkpoint_and_main_sources_unchanged']),
                same_config_max_code_difference=max(r['max_code_abs_difference_from_robot00'] for r in protocol['context_checks']),
                caveats=['Same-config records use the same deterministic calibration motion; this is not a changed-path robustness test.',
                         'Zero code is an inference intervention, not a separately trained history-only baseline.',
                         'Bootstrap resamples target configs; uncertainty is conditional on this fixed 35-donor bank.',
                         'Best donor and rank are descriptive test-set diagnostics; no donor is selected for deployment.'])
    matrices={}
    for subset in SUBSETS:
        arr=np.array([r['metrics'][subset]['mae'] for r in rows]);mat=arr[:,:n];matrices[subset]=mat
        matched=mat[np.arange(n),np.arange(n)];wrong=(mat.sum(1)-matched)/(n-1)
        zero,alternate,own=arr[:,n],arr[:,n+1],arr[:,n+2]
        difference=wrong-matched;rank=1+(mat<matched[:,None]-1e-7).sum(1)
        wins=(mat>matched[:,None]+1e-7).sum(1)
        counts=np.array([r['metrics'][subset]['frames'] for r in rows])
        result['subsets'][subset]={}
        for k,signal in enumerate(SIGNALS):
            m,w,z=float(matched[:,k].mean()),float(wrong[:,k].mean()),float(zero[:,k].mean())
            ci=np.percentile(difference[bootstrap,k].mean(1),[2.5,97.5])
            result['subsets'][subset][signal]=dict(unit=UNITS[k],matched_mae=m,mismatch_mean_mae=w,zero_mae=z,
                same_config_alternate_mae=float(alternate[:,k].mean()),own_prefix_mae=float(own[:,k].mean()),
                mismatch_delta=w-m,mismatch_increase_percent=100*(w/m-1),zero_increase_percent=100*(z/m-1),
                paired_delta_bootstrap_ci95=ci.tolist(),configs_with_positive_delta=int((difference[:,k]>1e-7).sum()),
                configs_with_correct_best=int((rank[:,k]==1).sum()),mean_correct_rank=float(rank[:,k].mean()),
                median_correct_rank=float(np.median(rank[:,k])),correct_pairwise_win_fraction=float(wins[:,k].sum()/(n*(n-1))),
                frame_weighted_matched_mae=float(np.average(matched[:,k],weights=counts)),
                frame_weighted_mismatch_mae=float(np.average(wrong[:,k],weights=counts)),
                max_same_config_mae_change=float(np.abs(alternate[:,k]-own[:,k]).max()),
                max_reference_donor_vs_own_mae_change=float(np.abs(matched[:,k]-own[:,k]).max()))
        result['per_config'][subset]=[]
        for i,name in enumerate(names):
            result['per_config'][subset].append(dict(config=name,frames=int(counts[i]),matched=matched[i].tolist(),
                mismatch_mean=wrong[i].tolist(),delta=difference[i].tolist(),zero=zero[i].tolist(),
                same_config_alternate=alternate[i].tolist(),own_prefix=own[i].tolist(),rank=rank[i].tolist(),
                correct_wins_against_34= wins[i].tolist(),descriptive_best_donor=[names[j] for j in mat[i].argmin(0)]))
    write_json(root/'summary.json',result)
    np.savez_compressed(root/'matrices.npz',**matrices)
    changes={subset:mat-mat[np.arange(n),np.arange(n)][:,None,:] for subset,mat in matrices.items()}
    for value in changes.values():
        assert np.array_equal(value[np.arange(n),np.arange(n)],np.zeros((n,3)))
    np.savez_compressed(root/'mae_change_matrices.npz',**changes)
    write_json(root/'mae_change_plot.json',dict(
        formula='delta[target,donor,signal] = MAE[target,donor,signal] - MAE[target,target,signal]',
        baseline='same-config robot_00 reference context (matrix diagonal)',
        rows=names,columns=names,signals=SIGNALS,units=UNITS,display_subset='all',
        sign='positive/red: worse; negative/blue: improved; diagonal: zero',
        annotation='signed values rounded to two decimals; near-zero rounded values displayed as +0.00',
        color_scale='symmetric around zero; shared Nm limits for both torque plots; separate N limits for force'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    values=changes['all'];torque_limit=max(float(np.abs(values[:,:,:2]).max()),.01)
    force_limit=max(float(np.abs(values[:,:,2]).max()),.01);limits=[torque_limit,torque_limit,force_limit]
    labels=['C'+str(int(name.rsplit('_',1)[-1])) for name in names]
    titles=('Motor MAE change vs own context','Tool external torque MAE change vs own context','Flange force MAE change vs own context')
    fig,axes=plt.subplots(1,3,figsize=(42,14),constrained_layout=True)
    for k,ax in enumerate(axes):
        im=draw_delta_matrix(ax,values[:,:,k],labels,titles[k],UNITS[k],limits[k])
        fig.colorbar(im,ax=ax,shrink=.8,fraction=.04,pad=.025,label='MAE change ('+UNITS[k]+')')
    fig.suptitle('MAE change = donor-context MAE - same-config-context MAE | red: worse | blue: improved',fontsize=20)
    fig.savefig(root/'mismatch_matrix.png',dpi=160);plt.close(fig)
    for k,signal in enumerate(SIGNALS):
        fig,ax=plt.subplots(figsize=(14,14),constrained_layout=True)
        im=draw_delta_matrix(ax,values[:,:,k],labels,titles[k],UNITS[k],limits[k],font_size=8)
        fig.colorbar(im,ax=ax,shrink=.8,fraction=.04,pad=.025,label='MAE change ('+UNITS[k]+')')
        fig.suptitle('All valid task frames | red: worse | blue: improved | green boxes: correct context',fontsize=12)
        fig.savefig(root/('mismatch_delta_'+signal+'.png'),dpi=180)
        fig.savefig(root/('mismatch_delta_'+signal+'.svg'))
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    colors=('#287c8e','#d56c38','#8b6db0')
    for k,(ax,title) in enumerate(zip(axes,('Motor torque','Tool external torque','Flange force'))):
        for offset,key,label,col in zip((-.25,0,.25),('matched_mae','mismatch_mean_mae','zero_mae'),('Correct','Other configs (mean)','Zero code'),colors):
            vals=[result['subsets'][s][SIGNALS[k]][key] for s in SUBSETS]
            ax.bar(np.arange(3)+offset,vals,.24,label=label,color=col)
        ax.set(xticks=np.arange(3),xticklabels=['All','Contact','Free'],ylabel='MAE ('+('N m' if k<2 else 'N')+')',title=title)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Context interventions | equal weights for 35 target configurations',fontsize=15)
    fig.savefig(root/'comparison.png',dpi=150);plt.close(fig)
    htmlparts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>35 config context 验证</title>',
               '<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1250px;margin:40px auto;padding:0 24px;color:#20313e}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0 36px}td,th{border-bottom:1px solid #dce3e8;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#f0f4f6}img{width:100%}.note{color:#526574}.matrix-scroll{overflow:auto;max-height:80vh;margin:20px 0}.delta-matrix{width:max-content;font-size:12px;font-variant-numeric:tabular-nums;margin:0}.delta-matrix td{min-width:46px;padding:7px 3px;text-align:center;border:0}.delta-matrix th{position:sticky;top:0;z-index:2;text-align:center}.delta-matrix th:first-child{left:0;z-index:3;min-width:60px}.delta-matrix tbody th{z-index:1}summary{cursor:pointer;font-weight:600}</style>',
               '<h1>35 个配置的 context 有效性验证</h1>',
               '<p>模型：'+html.escape(protocol['checkpoint'])+f'，epoch {protocol["checkpoint_epoch"]}。35 个配置 × 每配置 20 条任务轨迹 × 35 个 context 来源，共 {complete["cross_config_predictions"]:,} 次交叉预测，另加置零、同配置换记录和原记录对照。</p>',
               '<p>权重、归一化、history、重力、任务帧和标签固定，只替换 context code。每个配置内部按有效任务帧汇总，跨配置等权平均。电机／工具力矩对六个关节平均；外力对三个分量平均。错配为另外 34 个 donor 的等权平均。</p>']
    for si,subset in enumerate(SUBSETS):
        htmlparts.append('<h2>'+SUBLABELS[si]+'</h2>')
        tab=[]
        for k,key in enumerate(SIGNALS):
            m=result['subsets'][subset][key];ci=m['paired_delta_bootstrap_ci95']
            tab.append([LABELS[k]+' ('+UNITS[k]+')',f'{m["matched_mae"]:.4f}',f'{m["mismatch_mean_mae"]:.4f}',f'{m["zero_mae"]:.4f}',f'{m["mismatch_increase_percent"]:+.1f}%',f'[{ci[0]:.4f}, {ci[1]:.4f}]',f'{m["configs_with_positive_delta"]}/35',f'{m["configs_with_correct_best"]}/35'])
        htmlparts.append(table(['指标','正确 context','错配平均','置零','错配变化','差值 95% CI','正确优于错配平均','正确排名第一'],tab))
    for file in ('comparison.png','mismatch_matrix.png'):
        htmlparts.append('<img src="data:image/png;base64,'+base64.b64encode((root/file).read_bytes()).decode()+'">')
    htmlparts.append('<h2>相对正确 context 的 MAE 差值矩阵</h2><p>每个格子 = 该 donor 的 MAE − 该行正确 context 的 MAE。红色正值表示变差，蓝色负值表示改善，绿色框对角线为零。C0–C34 对应 scene_0000–scene_0034。下面的表格可横向滚动，悬停单元格可查看未舍入数值。</p>')
    for k,signal in enumerate(SIGNALS):
        htmlparts.append('<details><summary>'+LABELS[k]+' MAE 差值 ('+UNITS[k]+')</summary>')
        htmlparts.append('<p><a href="mismatch_delta_'+signal+'.png">打开高清 PNG</a> · <a href="mismatch_delta_'+signal+'.svg">打开矢量 SVG</a></p>')
        htmlparts.append(delta_table(values[:,:,k],matrices['all'][:,:,k],names,limits[k],UNITS[k]))
        htmlparts.append('</details>')
    htmlparts.append('<h2>逐配置结果：全部有效帧</h2>')
    for k,key in enumerate(SIGNALS):
        htmlparts.append('<h3>'+LABELS[k]+' MAE ('+UNITS[k]+')</h3>')
        tab=[]
        for r in result['per_config']['all']:
            tab.append([r['config'],f'{r["matched"][k]:.4f}',f'{r["mismatch_mean"][k]:.4f}',f'{r["delta"][k]:+.4f}',f'{r["zero"][k]:.4f}',r['rank'][k],f'{r["correct_wins_against_34"][k]}/34',r['descriptive_best_donor'][k]])
        htmlparts.append(table(['Config','正确','错配平均','错配−正确','置零','正确排名','正确优于错配数量','事后最优 donor'],tab))
    v=result['verification']
    htmlparts.extend(['<h2>核对与解释边界</h2>',
        f'<p>全部 700 条轨迹的 own-context 结果与原推理对照：最大 MAE 差异 {v["mae_max_difference"]:.3g}；电机、工具力矩和外力逐点最大差异分别为 {v["prediction_max_difference"]}。checkpoint 与主要源码哈希保持不变。</p>',
        f'<p>同配置不同记录之间的 context code 最大绝对差仅 {result["same_config_max_code_difference"]:.3g}。这些记录执行相同的确定性标定运动，所以同配置换记录对照不能替代换路径实验。</p>',
        '<p>置信区间通过重采样 35 个目标配置的配对差值计算，固定现有 donor 库。置零是推理干预，不能替代单独训练的无 context 模型。排名和最优 donor 为事后诊断，不用于重新选择部署 context。</p>',
        '<p>本实验检验正确配置的 context 是否改善当前模型预测；它不直接证明 embedding 已辨识出具体摩擦或伺服参数。</p></html>'])
    (root/'report.html').write_text('\n'.join(htmlparts))
    print(json.dumps(result['subsets'],indent=2))


if __name__=='__main__':main()
