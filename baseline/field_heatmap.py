"""固定网格的五时距空间图；保留所有无数据网格。"""
from collections import defaultdict
from pathlib import Path
import numpy as np


def draw_maps(result, output, observed=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import font_manager
    from datetime import datetime, timezone, timedelta

    font_names={f.name for f in font_manager.fontManager.ttflist}
    fonts=[s for s in ('PingFang SC','PingFang HK','Arial Unicode MS','Noto Sans CJK SC','SimHei') if s in font_names]
    cn=bool(fonts)
    def label(zh,en):
        return zh if cn else en
    first=np.asarray(result['prediction'],dtype=float)
    panels=[first]
    if observed is not None:
        panels.append(np.asarray(observed,dtype=float))
    cells=result['cells']
    values=np.concatenate([x[np.isfinite(x)] for x in panels])
    low,high=np.floor(values.min()),np.ceil(values.max())
    if low==high:
        low-=1;high+=1
    norm=Normalize(low,high)
    cmap=matplotlib.colormaps['viridis'].copy()
    cmap.set_bad('#e6eaed')
    unit=result['unit']
    is_field=result['quantity']=='electric_field_strength'
    title=label('五个预报时距的网格场强','Grid field forecasts') if is_field else label('留出轮次 · 固定网格接收电平','Held-out round | receiver level by grid')
    tz=timezone(timedelta(hours=8))
    when=datetime.fromtimestamp(result['anchor_time'],tz).strftime('%Y-%m-%d %H:%M:%S')
    subtitle=f"{when} UTC+8    /    {result['frequency_hz']/1e6:g} MHz    /    {result['bandwidth_hz']/1000:g} kHz    /    "+label('每格 10 m × 10 m','10 m x 10 m cells')
    with plt.rc_context({'font.family':fonts[:1]+['DejaVu Sans'],'axes.unicode_minus':False}):
        fig,axes=plt.subplots(len(panels),5,squeeze=False,figsize=(14,3.0*len(panels)+1.55))
        fig.subplots_adjust(left=.061,right=.94,bottom=.135,top=.80,wspace=.18,hspace=.28)
        fig.text(.061,.936,title,fontsize=21,weight='bold',color='#1d3440')
        fig.text(.061,.879,subtitle,fontsize=10,color='#455563')
        for row,table in enumerate(panels):
            for j in range(5):
                ax=axes[row,j]
                grid=np.full((100,100),np.nan)
                for (x,y),value in zip(cells,table[:,j]):
                    grid[y,x]=value
                mesh=ax.imshow(grid,origin='lower',extent=[0,1000,0,1000],interpolation='nearest',cmap=cmap,norm=norm)
                for (x,y),value in zip(cells,table[:,j]):
                    # A hollow ring locates the real 10 m pixel without expanding its footprint.
                    xy=((x+.5)*10,(y+.5)*10)
                    ax.scatter(*xy,s=46,facecolors='none',edgecolors='#263746',linewidths=.8)
                    ax.annotate(f'{value:.2f}' if np.isfinite(value) else 'N/A',xy,xytext=(0,8 if y<90 else -15),
                                textcoords='offset points',ha='center',fontsize=8,color='#142531',
                                bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1))
                ax.set_xticks([0,500,1000]);ax.set_yticks([0,500,1000])
                ax.tick_params(labelsize=7,length=2,colors='#495862',labelleft=j==0,labelbottom=row==len(panels)-1)
                if row==0: ax.set_title(label(f'第 {j+1} 分钟',f'+{j+1} min'),fontsize=12)
                if j==0: ax.set_ylabel(label('预测 · 北向米','Forecast | north (m)') if row==0 else label('实测 · 北向米','Observed | north (m)'))
                for spine in ax.spines.values():spine.set_color('#c6cfd5')
        cbax=fig.add_axes([.955,.25,.009,.41])
        fig.colorbar(mesh,cax=cbax)
        cbax.set_title(unit,fontsize=8)
        fig.text(.061,.045,label('横轴为东向米。环标出单个实测网格；数字与色标同单位。灰色表示没有可显示的观测或预测。','East axis in metres. Rings locate observed cells; grey cells have no data.'),fontsize=10)
        path=Path(output)
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=150,bbox_inches='tight',pad_inches=.17)
        plt.close(fig)


def test_snapshot(predictor,ds,seed,output):
    """同轮、同起报时刻、同频同带宽，按历史可用格数选图，不按未来误差挑图。"""
    from field_grids import forecast_grids
    groups=defaultdict(dict)
    for sid,t in ds.samples:
        s=ds.series[sid]
        key=(s['session'],int(s['times'][t]),s['frequency_hz'],s['bandwidth_hz'])
        if key[3]>0:
            groups[key].setdefault(s['grid_id'],(sid,t))
    if not groups:
        return None
    greatest=max(map(len,groups.values()))
    candidates=sorted(k for k,v in groups.items() if len(v)==greatest)
    key=candidates[np.random.default_rng(seed).integers(len(candidates))]
    histories=[]; truth=[]
    for grid_id,(sid,t) in sorted(groups[key].items()):
        s=ds.series[sid]
        h=slice(t-ds.history_steps+1,t+1)
        times=s['times'][h].tolist()
        histories.append(dict(grid_id=grid_id,cell=[int(k) for k in grid_id[1:].split('_')],
                              values=s['values'][h,0].tolist(),mask=s['mask'][h,0].tolist()))
        truth.append([float(s['values'][t+k,0]) if s['mask'][t+k,0] else None for k in ds.offsets])
    snapshot=forecast_grids(predictor,times=times,frequency_hz=key[2],bandwidth_hz=key[3],
                            unit='dBμV',grids=histories)
    draw_maps(snapshot,output,truth)
    return dict(file=str(output),session=key[0],observed=truth,**snapshot)
