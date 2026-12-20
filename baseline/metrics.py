"""缓存诊断与白皮书逐项计算。未明确的定义不自行补齐。"""
import numpy as np

def average(values,mask):
    a=np.asarray(values)[np.asarray(mask,dtype=bool)]
    return float(a.mean()) if a.size else None

def evaluate(pred,true,mask,task,step,label_kinds):
    if pred.shape!=true.shape or mask.shape!=true.shape:raise ValueError('预测、真值、掩码形状不一致')
    if not np.isfinite(pred).all():raise ValueError('模型预测包含非有限值，不能排除这些点再汇报精度')
    valid=mask.astype(bool)
    errors=pred-true
    result={'samples':len(pred),'valid_target_values':int(valid.sum()),
            'target_coverage':float(valid.mean()),'mae':average(abs(errors),valid),
            'rmse':float(np.sqrt(np.mean(errors[valid]**2))) if valid.any() else None,
            'label_kinds':sorted(set(label_kinds))}
    if task=='trajectory':
        distance=np.linalg.norm(errors,axis=-1); m=valid.all(axis=-1)
        point=np.where(distance<=100,1,np.clip((300-distance)/200,0,1))
        # 缺失预测/标签均不能冒充有效点。真值缺测不能参与正式计分。
        point=np.where(np.isfinite(distance),point,0)
        result.update(ade_m=average(distance,m),fde_m=average(distance[:,-1],m[:,-1]),
            within_100m=average(distance<=100,m),within_300m=average(distance<=300,m),
            official_total_score=None,
            score_note='二维时间桶诊断，不是白皮书逐真值时间戳的距离误差。')
    elif task=='field':
        error=abs(errors)
        result.update(within_3db=average(error<=3,valid),within_6db=average(error<=6,valid),
            official_field_score=None,
            score_note='正式场强须为标定场强标签。5网格×5时刻×0.2=5分，与白皮书10分冲突。')
    else:
        # 时间步等长，以有效观测时间计算窗口占用率。未观测时段不填0。
        count=valid.sum(axis=1); good=count>0
        p=(pred*valid).sum(axis=1)/np.maximum(count,1)
        y=(true*valid).sum(axis=1)/np.maximum(count,1)
        err=abs(p-y)
        result.update(observed_window_mae_percentage_points=average(err*100,good),
            official_occupancy_score=None,
            score_note='仅同一组已观测时间桶的比例差；不是逐源完整5分钟占用误差，不据此判定白皮书阈值。')
    result['by_horizon']={}
    for seconds in (60,120,180,240,300):
        j=seconds//step-1
        if seconds%step==0 and j<true.shape[1]:
            result['by_horizon'][str(seconds)]={'mae':average(abs(errors[:,j]),valid[:,j]),
                'coverage':float(valid[:,j].mean())}
            if task=='trajectory':result['by_horizon'][str(seconds)]['distance_m']=average(distance[:,j],m[:,j])
    return result

def official_field_score(pred,true):
    """形状必须是[5网格,5分钟]，单位一致的标定场强，缺失预测得0。"""
    p,y=np.asarray(pred,dtype=float),np.asarray(true,dtype=float)
    if p.shape!=(5,5) or y.shape!=(5,5) or not np.isfinite(y).all():
        raise ValueError('需要5×5完整实测场强真值')
    error=abs(p-y);score=np.where(error<=3,.2,np.where(error<=6,.1,0))
    raw=float(score.sum())
    if np.isinf(p).any():raise ValueError('场强预测不能为无穷大；缺失请使用null')
    return {'literal_point_score_sum':raw,'official_total_score':None,
            'within_3db':float((error<=3).mean()),'within_6db':float((error<=6).mean()),
            'missing_predictions':int(np.isnan(p).sum()),
            'note':'原文5网格×5次×0.2与10分钟、总10分冲突；仅记录逐点加和，不倍乘、不增加时刻。'}

def official_occupancy_score(pred,true,error_definition=None,*,allow_missing_truth=False):
    """定义未确认时只计算两种数学差异，不选择阈值口径。"""
    from decimal import Decimal
    p,y=np.asarray(pred,dtype=float),np.asarray(true,dtype=float)
    if p.ndim!=1 or not p.size or p.shape!=y.shape or np.isinf(y).any() or np.any((y<0)|(y>1)):
        raise ValueError('占用率应为0到1，逐源对齐且真值完整')
    if not allow_missing_truth and np.isnan(y).any():
        raise ValueError('逐源实测占用率缺失')
    if np.isinf(p).any() or np.any((p<0)|(p>1)):raise ValueError('预测占用率须在0到1之间，缺失使用null')
    if error_definition not in (None,'absolute_percentage_points','relative_percent'):
        raise ValueError('未知的占用误差定义')
    absolute=[];relative=[];scores=[];selected=[]
    for a,b in zip(p,y):
        e=abs(Decimal(str(a))-Decimal(str(b)))*100 if np.isfinite(a) and np.isfinite(b) else None
        r=e/Decimal(str(b)) if e is not None and b>0 else None
        absolute.append(float(e) if e is not None else None)
        relative.append(float(r) if r is not None else None)
        chosen=e if error_definition=='absolute_percentage_points' else r
        selected.append(float(chosen) if chosen is not None and error_definition else None)
        # 缺失预测或相对误差的零分母未规定如何计分，不暗设为0或满分。
        scores.append(None if chosen is None or error_definition is None else
                      .5 if chosen<3 else .3 if chosen<5 else .1 if chosen<10 else 0.)
    return {'error_definition':error_definition,'absolute_error_percentage_points':absolute,
            'relative_error_percent':relative,'selected_error':selected,'per_source':scores,
            'score_out_of_5':min(5.,sum(scores)) if all(s is not None for s in scores) else None}

def official_trajectory_score(predictions,truth):
    """列表元素为{id,times,positions}，positions 为统一米制2D/3D坐标。
    输入仅含预测区间；匿名轨迹使用匈牙利一对一匹配。插值不做区间外外推。
    """
    from scipy.optimize import linear_sum_assignment
    def aligned(p,t):
        ts=np.asarray(p['times'],dtype=float);pts=np.asarray(p['positions'],dtype=float)
        target=np.asarray(t['times'],dtype=float)
        dimension=len(t['positions'][0])
        if ts.size==0 and pts.size==0:
            return np.full((len(target),dimension),np.nan)
        if ts.ndim!=1 or pts.shape!=(len(ts),dimension) or np.any(np.diff(ts)<=0):
            raise ValueError('预测轨迹时间或坐标维度错误')
        if not np.isfinite(ts).all() or not np.isfinite(pts).all():
            raise ValueError('预测轨迹时间或坐标存在无效数值')
        return np.stack([np.interp(target,ts,pts[:,d],left=np.nan,right=np.nan) for d in range(pts.shape[1])],axis=1)
    if not truth:raise ValueError('真值轨迹为空')
    dimension=np.asarray(truth[0]['positions']).shape[-1]
    ids=[t.get('id') for t in truth if t.get('id') is not None]
    if len(ids)!=len(set(ids)):raise ValueError('真实轨迹ID重复，不能重复计分')
    for t in truth:
        ts=np.asarray(t['times']);pts=np.asarray(t['positions'])
        if ts.ndim!=1 or len(ts)==0 or pts.ndim!=2 or len(pts)!=len(ts) or pts.shape[1] not in (2,3):
            raise ValueError('真值轨迹时间或坐标维度错误')
        if np.any(np.diff(ts)<=0) or not np.isfinite(ts).all() or not np.isfinite(pts).all():
            raise ValueError('真值轨迹须完整有效且时间递增')
        if pts.shape[1]!=dimension:raise ValueError('所有轨迹须使用同一坐标维度')
    for p in predictions:aligned(p,truth[0])
    costs=np.full((len(truth),len(predictions)),1e12); distances={}
    for i,t in enumerate(truth):
        for j,p in enumerate(predictions):
            if p.get('id') is not None and t.get('id')!=p['id']:continue
            d=np.linalg.norm(aligned(p,t)-np.asarray(t['positions']),axis=1)
            distances[i,j]=d
            if np.isfinite(d).any():costs[i,j]=np.nanmean(d)
    # 已标注的源身份优先；匿名轨迹只匹配尚未被占用的真值轨迹。
    pairs=[];used_rows=set();used_cols=set()
    for i,t in enumerate(truth):
        known=[j for j,p in enumerate(predictions) if p.get('id') is not None and p['id']==t.get('id') and costs[i,j]<1e12]
        if known:
            j=min(known,key=lambda j:costs[i,j]);pairs.append((i,j));used_rows.add(i);used_cols.add(j)
    remaining=[i for i in range(len(truth)) if i not in used_rows]
    anonymous=[j for j,p in enumerate(predictions) if p.get('id') is None]
    if remaining and anonymous:
        rows,cols=linear_sum_assignment(costs[np.ix_(remaining,anonymous)])
        pairs.extend((remaining[i],anonymous[j]) for i,j in zip(rows,cols))
    scores=np.zeros(len(truth));matches=[]
    matched={}
    for i,j in pairs:
        if costs[i,j]>=1e12:continue
        d=distances[i,j];points=np.where(d<=100,1,np.clip((300-d)/200,0,1))
        points=np.where(np.isfinite(points),points,0)
        scores[i]=0.5*round(float(points.mean()),2)
        matches.append({'truth':int(i),'prediction':int(j),'score':float(scores[i])})
        matched[i]=(j,d)
    tracks=[]
    for i,t in enumerate(truth):
        j,d=matched.get(i,(None,np.full(len(t['times']),np.nan)))
        valid=np.isfinite(d)
        tracks.append({
            'truth_id':t.get('id'),'prediction_id':predictions[j].get('id') if j is not None else None,
            'prediction_index':int(j) if j is not None else None,
            'mean_distance_m':average(d,valid),
            'within_100m':int((d<=100).sum()),'between_100_and_300m':int(((d>100)&(d<=300)).sum()),
            'over_300m':int((d>300).sum()),'missing':int((~valid).sum()),
            'points':[{'timestamp':float(ts),'distance_m':float(e) if np.isfinite(e) else None,
                       'point_score':float(1 if e<=100 else max(0,(300-e)/200)) if np.isfinite(e) else 0.}
                      for ts,e in zip(t['times'],d)],
        })
    return {'score_out_of_5':min(5.,float(scores.sum())),'per_truth_track':scores.tolist(),'matches':matches,
            'per_track':tracks}
