"""Create a standalone Chinese validation report and CSV bundle."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED
from .validation_samples import DEST
from .evaluate import ACTIONS


def rows(name):
    with (DEST/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    summary=rows('summary')
    overall=summary[0]
    clips=rows('clips')
    failures=rows('worst_frames')
    def group(key):
        return [r for r in summary if r['group']==key]
    def fmt(r,k):
        return f"{float(r[k]):.2f}" if r[k] else '—'
    def table(records):
        text='<table><tr><th>分组</th><th>机位片段</th><th>角度 MAE °</th><th>RMSE °</th><th>角度覆盖 %</th><th>完整帧 %</th><th>PCK %</th></tr>'
        for r in records:
            label={'front':'正面','profile':'侧面','half-profile':'斜侧面','17':'17 号','18':'18 号'}.get(r['label'],r['label'])
            text+=f"<tr><td>{label}</td><td>{r['clips']}</td>"
            for k in ['mae_deg','rmse_deg','angle_coverage_pct','full_pct','pck20_pct']:
                text+='<td>'+fmt(r,k)+'</td>'
            text+='</tr>'
        return text+'</table>'
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RehabAI · 姿态估计验证</title><style>
body{margin:40px auto;padding:0 24px;max-width:980px;color:#152f45;font:16px/1.7 system-ui}
strong,small{color:#087663}h1{line-height:1.2}h2{margin-top:32px;border-bottom:2px solid #183e54}
section{display:flex;gap:14px;flex-wrap:wrap}aside{padding:14px;background:#edf6f6;flex:1;min-width:135px}b{display:block;font-size:29px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:6px;text-align:right;border-bottom:1px solid #deebee}th{background:#eaf1f6}
td:first-child,th:first-child{text-align:left}article{overflow:auto}p{color:#385366}tr:hover{background:#eefaf7}
@media print{body{margin:0;font-size:12px}td,th{font-size:11px}table,h2,section{break-inside:avoid}h2{break-after:avoid}}
</style><small>RehabAI　/　CV　·　13　 /　REHAB24-6</small><h1>单机位人体姿态估计验证</h1>"""
    html+=f"""<p>9 名参与者 · 6 类动作 · 94 次重复 · 双机位分别推理 · {int(overall['frames']):,} 个机位帧</p><section>"""
    for k,title,u in [('mae_deg','三维夹角 MAE','°'),('angle_coverage_pct','角度覆盖率','%'),('full_pct','完整帧率','%'),('pck20_pct','二维 PCK@0.20','%')]:
        html+=f'<aside>{title}<b>{fmt(overall,k)}{u}</b></aside>'
    html+=f"""</section><p>共 {overall['angle_total']} 个角度位置，其中 {overall['angle_n']} 个可比较。滤波前 MAE {fmt(overall,'raw_mae_deg')}°，滤波后 {fmt(overall,'mae_deg')}°，绝对误差第 95 百分位 {fmt(overall,'p95_abs_deg')}°。有预测的点单独计算时 PCK 为 {fmt(overall,'pck20_visible_pct')}%。</p>"""
    html+='<h2>手臂外展 · 单看右肩</h2>'
    for r in rows('angles'):
        if r['group']=='action_camera' and r['label'].startswith('Ex1_') and r['joint']=='right_shoulder':
            html+=f"<p>{r['label'][-2:]} 号机位：可用 {r['angle_n']} / {r['angle_total']} 帧，覆盖 {r['angle_coverage_pct']}%，右肩 MAE {fmt(r,'mae_deg')}°。 </p>"
    html+='<p>优先选 17 号机位对应的正面构图。两机位均含少量斜侧样本。侧面缺失时不要给出抬臂幅度判断。</p>'
    for title,key in [('动作表现','action'),('机位与拍摄方向','camera')]:
        html+=f'<h2>{title}</h2><article>'+table(group(key)+(group('view') if key=='camera' else []))+'</article>'
    html+='<p>同一机位拍摄不同动作时方向可能不同。拍摄方向由 17 号标注和两机位正交关系推定。各组动作构成不同，不能直接归因于视角。</p>'
    html+='<h2>关节误差</h2><table><tr><th>关节</th><th>MAE °</th><th>有符号偏差 °</th><th>绝对误差 P95 °</th><th>覆盖 %</th></tr>'
    for r in rows('angles'):
        if r['group']=='overall':
            side,part=r['joint'].split('_')
            name=('左' if side=='left' else '右')+dict(knee='膝',hip='髋',shoulder='肩',elbow='肘')[part]
            html+=f'<tr><td>{name}</td>'+''.join('<td>'+fmt(r,k)+'</td>' for k in ['mae_deg','bias_deg','p95_abs_deg','angle_coverage_pct'])+'</tr>'
    html+='</table><h2>优先复核的片段</h2>'
    low=min(clips,key=lambda r:float(r['angle_coverage_pct']))
    html+=f"""<p>覆盖最低：{low['video']} · {low['camera']} 号 · 第 {low['rep']} 次 · {low['action']}，帧 {low['start']}–{low['end']}，可用角度占 {low['angle_coverage_pct']}%。</p>"""
    for r in failures[:3]:
        html+=f"""<p>{r['video']} · {r['camera']} 号 · 第 {r['frame']} 帧 · {r['action']} · {r['joint']}，绝对误差 {r['abs_error_deg']}°。</p>"""
    html+='<h2>验证口径与边界</h2>'+''.join('<p>'+p+'</p>' for p in METHOD)
    (DEST/'report.html').write_text(html+'</html>',encoding='utf8')
    with ZipFile(DEST/'RehabAI-validation.zip','w',ZIP_DEFLATED) as archive:
        for p in [DEST/'report.html',*DEST.glob('*.csv')]:
            archive.write(p,p.name)


METHOD=[
'排除开发样本 PM_000 所属的 1 号参与者，按参与者、动作、正误标签，从官方分段表依次选取首个无动捕异常的重复。10 号仅覆盖部分动作。双机位分别运行，不把两个视角当成两个独立受试者。',
'MediaPipe Full v1，单人 VIDEO 模式，原始 30 FPS。每段独立启动，最多预热 10 帧。按原帧号 1 起算，不平移预测。仅 PM_000 人工抽查过对齐，其他片段沿用该假设。预测不读动捕坐标或正误标签。',
'可见度低于 0.5 的点不参与角度计算。两侧肩、肘、髋、膝按相同三点定义计算三维夹角。覆盖率分母为帧数乘 8，完整帧要求 12 点和 8 角齐全。误差仅用参考和预测均有效的位置，按角度观测数加权。偏差为预测减参考。不混入躯干倾角。',
'二维 PCK 分母为画面内且有有效尺度的官方投影点。预测距参考不超过该帧投影肩中点到髋中点距离的 20% 即命中，漏检算未命中。仅比较映射的 12 点。该阈值为本项目约定，投影躯干缩短时更严格。',
'这是已选片段的测量一致性验证。投影误差、解剖点定义差异、遮挡和多人入镜均可能影响结果。不能据此判断动作正误分类效果或术后患者的临床测量精度。']

if __name__=='__main__':
    main()
