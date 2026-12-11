"""用留出观测选择低频扫描速度模型，只使用同一轮的区间位移及其误差。"""
import numpy as np


def interval_clock(axis,measurements,*,support):
    """由留一区间预测选择速度修正的平滑程度，在指定的光学有效区间内积分。"""
    from scipy.interpolate import CubicSpline
    left,right,travel,var=measurements
    info=dict(independent_intervals=len(left),starts=left.tolist(),ends=right.tolist(),
              travel_um=travel.tolist(),standard_errors_um=np.sqrt(var).tolist())
    if len(left)<2:
        return axis.copy(),dict(info,observable=False,velocity_model='unobserved')
    centers=(left+right-1)/2
    pairs=np.arange(len(axis)-1)
    knots=np.unique(centers)
    # 速度由波包区间的均值观测，每条观测是区间内各帧对位移之和。
    basis=CubicSpline(knots,np.eye(len(knots)),bc_type='natural')(np.clip(pairs,knots[0],knots[-1]))
    B=np.stack([basis[a:b].sum(0) for a,b in zip(left,right)])
    y=(travel-(axis[right]-axis[left]))/np.sqrt(var)
    X=B/np.sqrt(var[:,None])
    # 对速度变化施加一阶差分惩罚。常速偏差可估，但所有帧对仍叠加各自的实测运动。
    D=np.diff(np.eye(len(knots)),axis=0)/np.sqrt(np.diff(knots))[:,None]
    gram=X.T@X
    rough=D.T@D
    unit=np.trace(gram)/np.trace(rough)
    scores=[];models=[]
    for strength in 10.**np.arange(-4,7,dtype=float):
        H=X@np.linalg.solve(gram+strength*unit*rough,X.T)
        lost=(y-H@y)/np.maximum(1-np.diag(H),1e-12)
        scores.append(lost**2)
        models.append(np.linalg.solve(gram+strength*unit*rough,X.T@y))
    # 包含可辨识的最简模型；最优留一损失一个标准误以内取更平滑者。
    column=X@np.ones(len(knots))
    H=np.outer(column,column)/np.dot(column,column)
    scores.append(((y-H@y)/np.maximum(1-np.diag(H),1e-12))**2)
    models.append(np.full(len(knots),np.dot(column,y)/np.dot(column,column)))
    scores=np.array(scores)
    best=int(np.argmin(scores.mean(1)))
    limit=scores[best].mean()+scores[best].std(ddof=1)/np.sqrt(len(left))
    if np.mean(y*y)<=limit:
        return axis.copy(),dict(info,observable=True,velocity_model='zero',correction_range_nm=[0.,0.],
                                loo_mean_normalized_error=float(np.mean(y*y)))
    choice=np.flatnonzero(scores.mean(1)<=limit)[-1]
    velocity=basis@models[choice]
    active=support[:-1]|support[1:]
    velocity[~active]=0
    correction=np.r_[0.,np.cumsum(velocity)]
    correction-=np.mean(correction[left])
    return axis+correction,dict(info,observable=True,constant_velocity_model=bool(choice==len(models)-1),
                 velocity_model='constant' if choice==len(models)-1 else 'varying',
                 correction_range_nm=(1000*np.array([velocity.min(),velocity.max()])).tolist(),
                 loo_mean_normalized_error=float(scores[choice].mean()))
