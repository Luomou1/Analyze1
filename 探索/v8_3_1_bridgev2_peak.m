function [heightNm,zNm,d]=v8_3_1_bridgev2_peak(cube,stepNm,k0RadPerUm,intensityMode)
% V8_3_1_BRIDGEV2_PEAK 由一轮原生干涉图联合恢复公共谱、扫描轨迹和高度。
%   [h,z,d]=v8_3_1_bridgev2_peak(cube,50)           % 全帧 High 2G 自动 K0
%   [h,z,d]=v8_3_1_bridgev2_peak(cube,50,10.9)      % 手动公共 K0，rad/um
% 输入维度为行×列×帧。stepNm、h、z 的单位为 nm。K0 留空或为 0 代表自动。
% uint16 为已解码 Mono12，uint8 为 8 位。浮点默认按 [0,1] 归一化，
% 超过 1 按 12 位计数。可显式指定 'normalized'、'counts12' 或 'counts8'。
% z 以信息最强帧为零点。缺乏观测支持的位置与步长为 NaN，完整模型见 d.modelPositionNm。
% 无共同条纹的分离区段按输入步长连接，跨段相对位移无独立观测。使用前核对轴向标定。
if nargin<3 || isempty(k0RadPerUm), k0RadPerUm=0; end
if nargin<4 || isempty(intensityMode), intensityMode='auto'; end
validateattributes(cube,{'single','double','uint16','uint8'},{'real','finite','3d','nonempty'});
validateattributes(stepNm,{'numeric'},{'scalar','real','finite','positive'});
[nr,nc,n]=size(cube); assert(n>=24 && nr>=32 && nc>=12,'v8_3:Size','图像或帧数不足');
step=double(stepNm)/1000;
assert(isnumeric(k0RadPerUm) && isscalar(k0RadPerUm) && isreal(k0RadPerUm) && ...
    isfinite(k0RadPerUm) && k0RadPerUm>=0 && double(k0RadPerUm)<pi/(2*step),...
    'bridge1:K0','K0 应为 0 或严格低于采样上限 pi/(2*stepUm) 的有限正数。');
[cube,maxCount,intensityMode]=decodeIntensity(cube,intensityMode);
x=reshape(permute(cube,[3,1,2]),n,[]); clear cube
saturated=any(x>=maxCount,1);
if k0RadPerUm==0
    [qc,commonK0RadPerUm,commonK0ValidPixels]=high2gCommonQ(x,step,maxCount);
    scaleMode='high2g automatic common k0';
    k0Source='automatic';
else
    commonK0RadPerUm=double(k0RadPerUm);
    qc=2*commonK0RadPerUm;
    commonK0ValidPixels=NaN;
    scaleMode='manual common k0';
    k0Source='manual';
end
ref=samplePatch(x,[nr,nc],maxCount);
visible=photonSupport(ref); assert(nnz(visible)>=4,'v8_3:WeakSignal','有条纹的曝光少于四帧');
assert(qc>0 && qc<pi/step,'v8_3:Band','主波段不能在原始帧中辨识');
lambda=4*pi/qc; width=initialBandwidth(ref.raw,step,lambda);
% 初始钟仅提供非线性迭代的起点；其平滑或相关性信息不进入联合目标、协方差或最终读数。
[rawIslands,litStrict,litClosed,detectMeta]=detectStrongIslands(ref,visible);
bridgeInfo=struct('applied',false,'islandCount',numel(rawIslands), ...
    'interIslandMode','single_connected','splitReason',detectMeta.splitReason, ...
    'minSharedNeckFrames',detectMeta.minSharedNeckFrames);
brState=[];
if numel(rawIslands)>=2
    [candBridge,candState]=bridgeIslandInit(ref,rawIslands,litStrict,litClosed,step,lambda,qc,detectMeta);
    if candBridge.applied
        bridgeInfo=candBridge;
        brState=candState;
    end
end
period=step*2*n; dq=2*pi/period;
if ~bridgeInfo.applied
    [z,starter]=opticalClock(ref,step,lambda,width,visible);
    initBw=starter.bandwidth; initPh=starter.phase;
else
    z=brState.zFull;
    initBw=brState.bandwidth; initPh=brState.phase;
    starter=struct('meanStep',bridgeInfo.bridgeStepNm/1000,'bandwidth',initBw,'phase',initPh, ...
        'observed',ismember((1:n).',bridgeInfo.activeFrames), ...
        'motion',struct('dynamic',brState.dynamic,'periodicCoefficients',[]));
end
% 频率网格覆盖观测谱主带和两侧可分辨谱分量。留出包络尾长以免时延循环卷绕。
[qs,initial]=opticalSpectrum(period,step,lambda,initBw,initPh);
% 时域振动产生额外边带；带宽起点以图像估计的连通谱包给出，自由复系数在其上更新。
pool=abs(initial); active=pool>=max(pool)*1e-3;
q=qs(active); s=initial(active);
if numel(q)<5
    [~,i]=min(abs(qs-qc)); ids=max(1,i-3):min(numel(qs),i+3);q=qs(ids);s=initial(ids);
end
assert(numel(q)>=3 && min(q)<qc && max(q)>qc,'v8_3:Band','有效谱带不包含给定的波数矩');
% 以高于噪声的光程差跨度决定独立谱节点间距；插值只用于频率积分。
% 频率积分点与可自由估计的复谱系数分开，Schur 消元只使用实际谱节点。
packet=max(abs(analyticRows(ref.raw-median(ref.raw,2))).^2-2*ref.variance,0);
t0=(0:n-1)*step; mass=max(sum(packet,2),eps); center0=(packet*t0.')./mass;
energy=packet.*(packet>2*log(n)*ref.variance); radius=sqrt(sum(energy.*(t0-center0).^2,2)./max(sum(energy,2),eps));
snr=max(packet,[],2)./ref.variance; aperture=median(radius.*sqrt(2*log(max(snr,exp(1)))));
spacing=max(1,round(pi/(max(aperture,step)*dq)));
knots=unique([1:spacing:numel(q),numel(q)]);
% 初始谱只为局部基函数的带宽和幅值定量级。每个谱节点的复权重独立可变；
% 这组线性基底允许非对称、多峰和随波数变化的谱相位。
% 独立条纹段之间缺少对谱尾的共同约束，保留紧支撑的线性插值。
% 连通区域在同一组节点上等权融合线性与三次样条基，兼顾平滑性与边界过冲。
basis=interp1(q(knots),eye(numel(knots)),q,'linear');
if ~bridgeInfo.applied && numel(knots)>=4
    basis=(basis+interp1(q(knots),eye(numel(knots)),q,'spline'))/2;
end
S=abs(s).*basis;
S=S./max(vecnorm(S,2,1),eps);
s=momentGauge(q,s,qc,S);
waveLength=2*pi/qc;
if ~bridgeInfo.applied
    h=wholeHeight(ref.raw.',z,q,s);
    use=isfinite(h); assert(nnz(use)>=8,'v8_3:Reference','可测参考曲线少于八条');
    ref.raw=ref.raw(use,:);ref.variance=ref.variance(use);h=h(use);
    % 全帧用于定标和初始化，仅让同一条纹包内有光学支持的帧参与联合拟合。
    % 暗区保留初始化预测，既不左右迭代的停止判断，也不标成有效测量。
    initPos=z;
    act=find(visible);
    refSub=struct('raw',ref.raw(:,act),'variance',ref.variance);
    [zAct,h,s,work,H]=jointFit(refSub,z(act),h,q,s,qc,S,...
        starter.motion.dynamic || ~isempty(starter.motion.periodicCoefficients),...
        starter.motion.periodicCoefficients,[],act-1,[],true(size(act)));
    z(act)=zAct;
    work.motionUpdateNm=1000*(z-initPos);
    [oa,ea,sa,ssa,anchorLocal,eigs]=observable(H,true(size(act)),waveLength);
    obs=false(n,1); obs(act)=oa; sd=nan(n,1); sd(act)=sa; anchor=act(anchorLocal);
    edges=false(n-1,1); stepSd=nan(n-1,1); adjacent=find(diff(act)==1);
    edges(act(adjacent))=ea(adjacent); stepSd(act(adjacent))=ssa(adjacent);
else
    act=bridgeInfo.activeFrames;
    pxUse=[]; hInit=[];
    for m=1:bridgeInfo.islandCount
        pm=brState.pxGroups{m};
        cm=bridgeInfo.cores{m};
        hm=wholeHeight(ref.raw(pm,cm).',z(cm),q,s);
        ok=isfinite(hm);
        pxUse=[pxUse; pm(ok)]; %#ok<AGROW>
        hInit=[hInit; hm(ok)]; %#ok<AGROW>
    end
    assert(numel(pxUse)>=8,'v8_3:Reference','多孤岛可测参考曲线少于八条');
    refSub=struct('raw',ref.raw(pxUse,act),'variance',ref.variance(pxUse));
    h=hInit;
    zBefore=z;
    [zSub,h,s,work,Hsub]=jointFit(refSub,z(act),h,q,s,qc,S,brState.dynamic,[],brState.islandBasis,act-1,brState.islandConstraint,true(numel(act),1));
    z(act)=zSub;
    initPos=zBefore;
    work.motionUpdateNm=1000*(z-zBefore);
    % 多孤岛模式下在各孤岛内部单独核验相对可观测性，跨岛相对平移由全局趋势约束给出。
    obs=false(n,1); sd=nan(n,1); stepSd=nan(n-1,1); edges=false(n-1,1);
    for m=1:bridgeInfo.islandCount
        cm=bridgeInfo.cores{m};
        [~,loc]=ismember(cm,act);
        [om,em,sdm,ssm]=observable(Hsub(loc,loc),true(numel(loc),1),waveLength);
        obs(cm)=om;
        sd(cm)=sdm;
        if numel(cm)>=2
            edges(cm(1:end-1))=em;
            stepSd(cm(1:end-1))=ssm;
        end
    end
    diagScore=zeros(n,1); diagScore(act)=diag(Hsub); diagScore(~obs)=-Inf;
    [~,anchor]=max(diagScore);
    eigs=eig((Hsub+Hsub.')/2,'vector');
end
work.activeFrames=act;
if isfinite(work.largestMotionFrame)
    work.largestMotionFrame=act(work.largestMotionFrame);
end
model=1000*(z-z(anchor)); zNm=model;zNm(~obs)=NaN;
dh=diff(model);dh(~edges)=NaN;
if nnz(obs)>=4
    heightNm=reshape(1000*wholeHeight(x(obs,:),z(obs),q,s),nr,nc);
else
    heightNm=nan(nr,nc);
end
% 同一像素只要有一次饱和，整条强度曲线即不参与最终计量。
heightNm(saturated)=NaN;
bridgeInfo.relativeOffsetObserved=~bridgeInfo.applied && bridgeInfo.islandCount<=1;
bridgeInfo.nominalAnchoring=bridgeInfo.applied;
if bridgeInfo.applied
    % 每一段的零点由输入步长确定，段间误差不在各段内部的条件标准差内。
    means=cellfun(@mean,bridgeInfo.cores);
    bridgeInfo.offsetSensitivityFrames=diff(means);
    bridgeInfo.uncertaintyScope='within-island only';
end
qWeights=(abs(s)/max(abs(s))).^16;
qMoment=sum(q.*qWeights)/sum(qWeights);
assert(isfinite(qMoment) && abs(qMoment-qc)<=1e-7*qc,'bridge1:ScaleMismatch',...
    '联合拟合未能保持指定的 K0。请核对波数、步长与条纹频带。');
d=struct('algorithm','v8-3-1-bridgev2-peak','k0Source',k0Source,'inputMode',intensityMode,...
    'saturatedPixels',nnz(saturated),'validPixels',nnz(isfinite(heightNm)),...
    'positionNm',zNm,'modelPositionNm',model,'stepNm',dh,...
    'observed',obs,'stepObserved',edges,'positionStdNm',1000*sd,'stepStdNm',1000*stepSd,...
    'scaleMode',scaleMode,'commonQradPerNm',qc/1000,'commonK0RadPerUm',commonK0RadPerUm,'commonK0ValidPixels',commonK0ValidPixels,...
    'spectralQradPerNm',q/1000,'spectrum',s,'qMomentRadPerNm',qMoment/1000,'gaugePower',16,...
    'informationEigenvaluesPerUm2',eigs,'referenceHeightNm',1000*h,'modelOriginNm',1000*z(anchor),...
    'iterations',work.iterations,'converged',work.converged,'termination',work.termination,...
    'initialModelPositionNm',1000*initPos,'bridge',bridgeInfo,'initialClock',starter,'independentSpectralKnotsRadPerNm',q(knots)/1000,'fit',work);
end

function [cube,limit,mode]=decodeIntensity(cube,mode)
mode=validatestring(mode,{'auto','counts8','counts12','normalized'});
lo=double(min(cube,[],'all')); hi=double(max(cube,[],'all'));
if strcmp(mode,'auto')
    if isa(cube,'uint8')
        mode='counts8';
    elseif isfloat(cube) && hi<=1
        mode='normalized';
    else
        mode='counts12';
    end
end
if strcmp(mode,'normalized')
    assert(lo>=0 && hi<=1,'bridge1:Intensity','归一化数据应落在 [0,1]。');
    cube=single(cube).*single(4095);
    limit=4095;
else
    if strcmp(mode,'counts8'), limit=255; else, limit=4095; end
    assert(lo>=0 && hi<=limit,'bridge1:Intensity','输入计数越界。请先解码高位对齐的原始图像。');
end
end

function s=momentGauge(q,s,center,S)
% 在真实自由谱节点上回缩到 16 次幂幅值加权峰值波数等式，与 high2g 功率谱峰值口径严格对齐。
pPow=16;
f=(q-center)/center; coeff=S\s;
[~,ix]=max(abs(S),[],1); knots=f(ix);
for j=1:30
    m=abs(s); ms=max(max(m),realmin); r=m/ms;
    w=r.^pPow; sw=sum(w);
    if sw<=realmin, break; end
    err=sum(f.*w)/sw;
    if abs(err)<5e-13, break; end
    tangent=S*(coeff.*knots);
    dw=pPow*(r.^(pPow-2)).*real(conj(s).*tangent)/(ms*ms);
    dw(m<=realmin)=0;
    deriv=sum((f-err).*dw)/sw;
    if ~isfinite(deriv) || abs(deriv)<eps, break; end
    stepA=max(-2,min(2,-err/deriv));
    coeff=coeff.*exp(stepA*knots); s=S*coeff;
end
s=s/norm(s);
end

function [z,h,s,w,H]=jointFit(ref,z,h,q,s,center,S,dynamic,osc,subBasis,tIdx,islandC,visible)
% 像素的直流与调制幅值解析消元，参考高度按像素消元，然后仅对实际谱节点取 Schur 补。
pPow=16;
n=numel(z); path=z; weight=1./sqrt(ref.variance); raw=ref.raw-mean(ref.raw,2);
% 保留原版的三项容差和连续两次通过规则。多出的一次计算在接受步之后复核信息矩阵。
maxUpdates=120; refreshAfter=4; P=zeros(n); sigma=Inf;
lossHist=nan(maxUpdates+1,1); dataLoss=lossHist; sigmaPath=lossHist;
status='iteration limit'; stdGradient=NaN; trust=1e-4; streak=0;
scaleMove=NaN; relDrop=NaN; gradLimit=NaN; acceptedSteps=0;
zMove=NaN; hMove=NaN; spectrumMove=NaN; maxFrame=NaN; nModes=0;
for iter=1:numel(lossHist)
    [wave,der,A,B]=fringeField(z,h,q,s);
    amp=max(0,amplitude(wave,raw)); resid=(raw-amp.*wave).*weight;
    g=der.*(amp.*weight); unit=wave./max(vecnorm(wave,2,2),eps);
    gh=g-mean(g,2);gh=gh-unit.*sum(unit.*gh,2);nh=max(sum(gh.^2,2),eps);
    hu=gh./sqrt(nh); rh=sum(gh.*resid,2); r=resid-hu.*sum(hu.*resid,2);
    Gu=g.*unit; Gv=g.*hu;
    G=diag(sum(g.^2,1))-g.'*g/n-Gu.'*Gu-Gv.'*Gv;
    gz=sum(g.*r,1).';
    [C,D,gs]=spectrumNormal(A,B,amp.*weight,r,g,unit,hu);
    mAbs=abs(s); ms=max(max(mAbs),eps); rAbs=mAbs/ms;
    moment=(q-center).*(rAbs.^(pPow-2)).*s;
    moment(mAbs<=eps)=0;
    phaseDirection=1i*q.*s;
    % 将三个规范切向各自单位化后再求正交补，避免高次幂下 moment 范数过小影响 null 数值条件数。
    u1=s/max(norm(s),eps);
    u2=phaseDirection/max(norm(phaseDirection),eps);
    u3=moment/max(norm(moment),eps);
    directions=[u1,u2,u3];
    Bspec=blkdiag(S,S); N=Bspec*null(([real(directions);imag(directions)].')*Bspec);
    C=C*N; D=N.'*D*N; gs=N.'*gs;
    [U,L]=eig((D+D.')/2,'vector'); use=L>max(1,sqrt(eps)*max(abs(L)));
    invD=(U(:,use)./L(use).')*U(:,use).';
    H=G-C*invD*C.'; H=(H+H.')/2; score=gz-C*(invD*gs);
    % 运动方差只用有光学支持、足以区分相位分支的模态估计。预热后再估计一次，
    % 然后固定目标函数。跨两个不同惩罚强度的目标值不能直接作收敛比较。
    if dynamic && (iter==1 || iter==refreshAfter+1)
        [P,sigma,nModes]=motionPrecision(H,score,z,osc,tIdx,islandC,visible,2*pi/center);
        streak=0;
    end
    sigmaPath(iter)=sigma;
    drift=P*z;score=score-drift;
    dataLoss(iter)=sum(resid.^2,'all');
    val=dataLoss(iter)+z.'*drift; lossHist(iter)=val;
    if streak>=2, status='converged'; break; end
    if iter==numel(lossHist),break;end
    % H 只含数据，正则只进入更新。多孤岛更新保持各段的均值不变。
    Mmat=(H+P+(H+P).')/2;
    if ~isempty(subBasis)
        Hb=subBasis.'*Mmat*subBasis; Hb=(Hb+Hb.')/2;
        [vb,f]=eig(Hb,'vector'); keep=f>max(max(abs(f))*n*eps,(center/(2*pi))^2);
        if ~any(keep),status='insufficient information';break;end
        v=subBasis*vb(:,keep); f=f(keep);
        if ~dynamic
            tDir=subBasis*(subBasis.'*(tIdx-mean(tIdx)));
            if norm(tDir)>eps, v=tDir/norm(tDir); f=max(v.'*Mmat*v,eps); end
        end
    else
        [v,f]=eig(Mmat,'vector'); keep=f>max(max(abs(f))*n*eps,(center/(2*pi))^2);
        if ~any(keep),status='insufficient information';break;end
        v=v(:,keep); f=f(keep);
        if ~dynamic
            v=tIdx-mean(tIdx);v=v/norm(v);f=max(v.'*Mmat*v,eps);
        end
    end
    Gproj=v.'*score;
    stdGradient=sqrt(max(0,sum(Gproj.^2./f)+gs.'*invD*gs+sum(rh.^2./nh)));
    accepted=false;
    for attempt=1:8
        % 在同一个 LM 子问题中同时阻尼谱与位置增量，未加入阻尼的 H 单独用于计量评价。
        lmS=(U(:,use)./(L(use)+trust*max(L)).')*U(:,use).';
        lmH=v.'*(G-C*lmS*C.'+P)*v;
        dz=v*((lmH+trust*max(f)*eye(size(lmH)))\(v.'*(gz-C*lmS*gs-drift)));
        ds=N*(lmS*(gs-C.'*dz));
        k=numel(q); ds=ds(1:k)+1i*ds(k+1:end);
        change=real((B.*ds.')*A.').*(amp.*weight);
        dh=(sum(gh.*(g.*dz.'+change),2)-rh)./nh;
        a=min(1,pi/(2*max(q)*max([abs(dz);abs(dh);eps])));
        for back=1:12
            sz=momentGauge(q,s+a*ds,center,S); zz=z+a*dz; hh=h+a*dh;
            W=fringeField(zz,hh,q,sz); aa=max(0,amplitude(W,raw));
            value=sum(((raw-aa.*W).*weight).^2,'all')+zz.'*P*zz;
            if value<=val
                accepted=true;break
            end
            a=a/2;
        end
        if accepted,break;end
        trust=10*trust;
    end
    if ~accepted,status='local stagnation';break;end
    z=zz;h=hh;s=sz;trust=max(trust/2,1e-9);
    acceptedSteps=acceptedSteps+1;
    [zMove,maxFrame]=max(abs(a*dz)); hMove=max(abs(a*dh)); spectrumMove=norm(a*ds);
    scaleMove=max([zMove*center,hMove*center,spectrumMove]);
    relDrop=(val-value)/max(val,1);
    gradLimit=sqrt(numel(f)+numel(gs)+numel(h))*0.1;
    if relDrop<=1e-6 && scaleMove<1e-3 && stdGradient<gradLimit && (~dynamic || iter>refreshAfter)
        streak=streak+1;
    else
        streak=0;
    end
end
w=struct('termination',status,'iterations',iter,'converged',strcmp(status,'converged'),...
    'acceptedSteps',acceptedSteps,'objective',lossHist(1:iter),'dataLoss',dataLoss(1:iter),...
    'scaledGradient',stdGradient,'gradientLimit',gradLimit,'maxScaledUpdate',scaleMove,...
    'relativeDrop',relDrop,'largestMotionFrame',maxFrame,'maxMotionChangeNm',1000*zMove,...
    'maxHeightChangeNm',1000*hMove,'spectrumChange',spectrumMove,'motionUpdateNm',1000*(z-path),...
    'innovationSigmaNm',1000*sigma,'sigmaHistoryNm',1000*sigmaPath(1:iter),...
    'motionModes',nModes,'referenceWeightedResidualRMS',sqrt(dataLoss(iter)/numel(raw)));
end

function [P,sigma,nModes]=motionPrecision(H,g,z,osc,tIdx,islandC,visible,fringe)
% 用去除固定运动后的高信息分量估计随机位移的尺度。暗帧保留在波形拟合中，
% 但不让其近零曲率经 g/f 放大后反过来支配整段扫描的运动正则强度。
n=numel(z); t=tIdx-mean(tIdx);
if isempty(islandC), X=[ones(n,1),t]; else, X=[islandC,t]; end
if ~isempty(osc), X=[X,cos(osc(3)*t),sin(osc(3)*t)]; end
P=zeros(n);sigma=Inf;nModes=0;
in=find(visible & diag(H)>0);
if numel(in)<size(X,2)+4,return;end
A=H(in,in); b=g(in); Z=orth(X(in,:));
AZ=A*Z; small=Z.'*AZ;
prof=AZ*pinv(small,sqrt(eps)*norm(small));
Hr=A-prof*AZ.'; gr=b-prof*(Z.'*b);
[U,f]=eig((Hr+Hr.')/2,'vector');
% 位移标准差应小于条纹周期的 1/32（对应约 0.2 rad），一阶位移近似才可靠。
active=f>max(sqrt(eps)*max(abs(f)),(32/fringe)^2);
f=f(active); U=U(:,active);
delta=(U.'*gr)./f;
% 未阻尼牛顿步跨过四分之一周期的方向在当前线性化点无法区分支路。
use=isfinite(delta) & abs(delta)<fringe/4;
nModes=nnz(use); if nModes<4,return;end
noise=1./f(use); y=U(:,use).'*z(in)+delta(use);
loss=@(v)sum(log(v+noise)+y.^2./(v+noise));
upper=max(max(y.^2),eps);
v=fminbnd(loss,0,upper,optimset('TolX',max(eps,upper*1e-8),'Display','off'));
sigma=sqrt(max(v,median(noise)));
% 不惩罚平移、平均速度和被强度支持的周期项。暗区模型值不算作新观测。
Q=orth(X); P=(eye(n)-Q*Q.')/(sigma^2); P=(P+P.')/2;
end

function [observed,edge,sd,ss,anchor,f]=observable(H,visible,fringe)
% 位置零点选在信息量最大的有效曝光。伪逆方差之外再检验每个对比的零空间分量。
n=size(H,1); score=diag(H);score(~visible)=-Inf; [~,anchor]=max(score);
ix=setdiff(1:n,anchor); G=H(ix,ix); [V,f]=eig((G+G.')/2,'vector');
tol=max(abs(f))*eps*n*8; resolved=f>tol;
A=eye(n);A=A(:,ix); D=diff(eye(n));D=D(:,ix);
[sd,support]=varianceOf(A,V,f,resolved);[ss,edges]=varianceOf(D,V,f,resolved);
observed=visible & support & sd<fringe/4; sd(~observed)=NaN;
edge=edges & ss<fringe/4 & observed(1:end-1)&observed(2:end);ss(~edge)=NaN;
end

function [sd,ok]=varianceOf(D,V,f,resolved)
coeff=D*V; removed=sum(coeff(:,~resolved).^2,2);sd=sqrt(max(0,(coeff(:,resolved).^2)*(1./f(resolved))));
ok=removed<sqrt(eps)*size(V,1);
end

function h=wholeHeight(raw,z,q,s)
% 每个像素独立消去背景与非负调制幅值。在整个扫描范围最大化归一化相关，等价于最小原强度残差。
% 网格定位后由同一相关峰的邻点作连续插值。无显著条纹时记为 NaN。
n=numel(z); gridStep=2*pi/(32*max(q)); grid=(min(z):gridStep:max(z)).';
E=exp(1i*z*q.'); E=E-mean(E,1);
[U,R]=qr([real(E),-imag(E)],0);
phase=s.*exp(-1i*q*grid.'); A=R*[real(phase);imag(phase)]; A=single(A./max(vecnorm(A,2,1),eps)); U=single(U.');
h=nan(size(raw,2),1); stride=max(64,min(4096,floor(2e6/numel(grid))));
for j=1:stride:numel(h)
    ix=j:min(j+stride-1,numel(h)); y=single(raw(:,ix));y=y-mean(y,1); score=A.'*(U*y);
    [peak,id]=max(score,[],1); col=1:numel(id);pos=id+(col-1)*numel(grid);
    left=score(max(1,id-1)+(col-1)*numel(grid));right=score(min(numel(grid),id+1)+(col-1)*numel(grid));
    shift=(left-right)./(2*min(-eps('single'),left-2*score(pos)+right));shift(id==1|id==numel(grid))=0;
    out=grid(id(:))+gridStep*double(shift(:));
    noise=max(1/12,(sum(y.^2,1,'double')-double(peak).^2)/max(n-3,1));
    out(peak<=sqrt(2*log(numel(grid)/.01)*noise))=NaN;h(ix)=out;
end
end

function width=initialBandwidth(raw,step,lambda)
% FFT 谱瓣给出相对带宽的起点，随后用未平滑的原强度连同步长重新拟合。
n=size(raw,2); nf=2^nextpow2(4*n); ac=raw-mean(raw,2);
power=mean(abs(fft(ac,nf,2)).^2,1); power=power(1:nf/2+1);
amp=sqrt(max(power-median(power(round(.85*numel(power)):end)),0));
q=(0:nf/2)*2*pi/(nf*step); amp(q<pi/lambda)=0;
[peakValue,peak]=max(amp); assert(peakValue>0,'v8_3:Spectrum','缺少可识别条纹谱。');
[lo,hi]=contiguousBand(amp,peak,.5);
width=lambda*max(q(2),q(hi)-q(lo)+q(2))/q(peak);
end

function [q,s,ds]=opticalSpectrum(period,step,lambda,width,phase)
% 波长域高斯谱经反射式 q=4π/λ 映到机械波数。归一化前保留雅可比 1/q^2。
q=(1:max(3,floor(period/(2*step))))'*(2*pi/period);
offset=(4*pi./q-lambda)/width;
exponent=4*log(2)*offset.^2;
v=exp(-exponent)./q.^2;
sw=sum(v);
assert(sw>0 && isfinite(sw),'v8_3:Spectrum','光谱超出可采样频带。');
w=v/sw; s=w.*exp(1i*phase);
if nargout>2
    dw=(2*exponent.*v)/sw;
    ds=(dw-w*sum(dw)).*exp(1i*phase);
end
end

function [z,clock]=opticalClock(ref,step,lambda,width,visible)
[p,n]=size(ref.raw); t=(0:n-1)'-(n-1)/2; span=(n-1)/2;
origin=span*step; position=t*step+origin; fourierPeriod=2*n*step;
phase=0; meanStep=step; wavePeriod=lambda/2;
height=initialHeight(ref.raw,position,step,lambda,width,fourierPeriod,wavePeriod);
deviation=zeros(n,1);
[meanStep,width,phase,height]=fitLine(ref,t,origin,deviation,meanStep,width,phase,height, ...
    lambda,step,fourierPeriod,wavePeriod,10,[]);
line=t*meanStep+origin; osc=[]; used=true(n,1);
[q,s]=opticalSpectrum(fourierPeriod,step,lambda,width,phase); tab=referenceTable(q,s,fourierPeriod);
[dynamic,test,threshold,score,information,support]=departure(ref,line,height,tab,visible,wavePeriod);
periodicEvidence=NaN;
if dynamic
    % 在有束缚力的曝光上用任意频率的正弦最小二乘检验是否存在周期运动。
    % 频率、两个正交振幅、平均步长和谱宽随后同时回到原强度上拟合。
    [proposal,neff]=periodicStart(t,score,information,support);
    if ~isempty(proposal)
        [sp,w,ph,hp,proposal]=fitLine(ref,t,origin,deviation,meanStep,width,phase,height, ...
            lambda,step,fourierPeriod,wavePeriod,14,proposal);
        zp=t*sp+origin+oscillation(t,proposal);
        [qp,ss]=opticalSpectrum(fourierPeriod,step,lambda,w,ph); tp=referenceTable(qp,ss,fourierPeriod);
        r0=referenceResidual(ref.raw,line,height,tab)./sqrt(ref.variance);
        rp=referenceResidual(ref.raw,zp,hp,tp)./sqrt(ref.variance);
        % 模型选择使用连续频率优化后的原始强度损失；有限采集的频率搜索付出自由度代价。
        periodicEvidence=neff*log(sum(r0.^2,'all')/max(sum(rp.^2,'all'),realmin))-3*log(neff)-2*log(n);
        if periodicEvidence>0
            meanStep=sp; width=w; phase=ph; height=hp; osc=proposal; line=zp;
            [dynamic,test,threshold]=departure(ref,line,height,tp,visible,wavePeriod);
        end
    end
end
ar=[0,0]; sigma=0; it=0;
if dynamic
    % 初始扫描的小尺度偏差直接由原始曝光定位，不将不确定的 Hilbert 绕级误差累积到暗区。
    for it=1:5
        previous=deviation;
        [q,s]=opticalSpectrum(fourierPeriod,step,lambda,width,phase);
        tab=referenceTable(q,s,fourierPeriod); line=t*meanStep+origin+oscillation(t,osc);
        [deviation,ar,sigma,used]=frameProfile(ref,line,height,tab,wavePeriod,visible,deviation);
        [deviation,height,dslope]=coupledCorrection(ref,line,deviation,height,tab,wavePeriod,ar,sigma,t);
        meanStep=meanStep+dslope;
        [meanStep,width,phase,height,osc]=fitLine(ref,t,origin,deviation,meanStep,width,phase,height, ...
            lambda,step,fourierPeriod,wavePeriod,4,osc);
        if max(abs(deviation-previous))<1e-5, break; end
    end
end
z=origin+t*meanStep+oscillation(t,osc)+deviation;
[q,s]=opticalSpectrum(fourierPeriod,step,lambda,width,phase); tab=referenceTable(q,s,fourierPeriod);
[~,amp,~,der]=referenceResidual(ref.raw,z,height,tab);
information=sum(((amp./sqrt(ref.variance)).*der).^2,1)';
direct=used & visible & information>(12/wavePeriod)^2;
motion=struct('affineTest',test,'threshold',threshold,'dynamic',dynamic,'iterations',it,...
    'periodicCoefficients',osc,'periodicEvidence',periodicEvidence,'ar',ar, ...
    'innovationSdNm',1000*sigma,'references',p,'extrapolated',~direct);
clock=struct('meanStep',meanStep,'bandwidth',width,'phase',phase,'observed',direct,'motion',motion);
% 高度匹配阶段和输出阶段使用相同零点；唯一的坐标平移不改变尺度或相邻步长。
z=z-z(1);
end

function [yes,test,threshold,score,info,support]=departure(ref,z,h,tab,visible,fringe)
[res,amp,~,der]=referenceResidual(ref.raw,z,h,tab);
u=(amp./sqrt(ref.variance)).*der; r=res./sqrt(ref.variance);
info=sum(u.^2,1)'; contrib=r.*u; score=sum(contrib,1)';
support=visible & info>(12/fringe)^2; df=nnz(support);
% 同一帧参考块的得分离散度估计真实读数噪声，避免尾段 MAD 的有限样本偏差。
V=sum((contrib-mean(contrib,1)).^2,1)'*size(r,1)/max(1,size(r,1)-1);
individual=score(support).^2./max(V(support),info(support));
test=sum(individual); threshold=df+2*sqrt(df*log(100))+2*log(100);
yes=df>=4 && test>threshold && max(individual)>2*log(max(2,df)/.01);
end

function [osc,neff]=periodicStart(t,score,info,support)
osc=[]; neff=0; ix=find(support); if numel(ix)<9, return; end
val=score(ix)./info(ix); T=t(ix);
% 采用光强导数给出的逐帧信息权重；单平台在条纹极值处没有足够斜率来判别运动。
w=sqrt(info(ix)/max(info(ix))); nuisance=[ones(size(T)),T]; weighted=nuisance.*w;
target=w.*val; [Q,~]=qr(weighted,0); target=target-Q*(Q'*target);
n=numel(t);
omega=2*pi*(4:2*n-1)/(4*n); loss=inf(size(omega)); coeff=zeros(2,numel(omega));
for i=1:numel(omega)
    X=w.*[cos(omega(i)*T),sin(omega(i)*T)]; X=X-Q*(Q'*X);
    G=X.'*X; if rcond(G)<1e-8, continue; end
    beta=G\(X.'*target); coeff(:,i)=beta; loss(i)=sum((target-X*beta).^2);
end
[best,j]=min(loss); neff=(sum(w.^2)^2)/sum(w.^4);
if isfinite(best) && neff>4, osc=[coeff(:,j);omega(j)]; end
end

function e=oscillation(t,osc)
if isempty(osc), e=zeros(size(t)); else, e=osc(1)*cos(osc(3)*t)+osc(2)*sin(osc(3)*t); end
end

function h=initialHeight(raw,z,step,lambda,width,period,fringe)
[q,s]=opticalSpectrum(period,step,lambda,width,0);
tab=referenceTable(q,s,period); delta=min(step/2,fringe/12);
grid=linspace(z(1),z(end),ceil((z(end)-z(1))/delta)+1)';
F=referenceValues(z.'-grid,tab); F=F-mean(F,2);
[~,id]=max((raw-mean(raw,2))*(F./max(vecnorm(F,2,2),eps))',[],2);
h=refineReferences(raw,z,grid(id),tab,4);
end

function [slope,width,phase,h,osc]=fitLine(ref,t,origin,e,slope,width,phase,h,lambda,step,P,fringe,limit,osc)
scaled=t/max(abs(t)); noise=sqrt(ref.variance);
for it=1:limit
    z=origin+t*slope+e+oscillation(t,osc);
    [q,s,ds]=opticalSpectrum(P,step,lambda,width,phase);
    tab=referenceTable(q,s,P);
    h=refineReferences(ref.raw,z,h,tab,2);
    [r,a,f,df]=referenceResidual(ref.raw,z,h,tab); r=r./noise;
    U=(a./noise).*df; f=f-mean(f,2); f=f./max(vecnorm(f,2,2),eps);
    uh=-nuisance(U,f); hnorm=max(sum(uh.^2,2),realmin); hh=uh./sqrt(hnorm);
    J={nuisance(U.*scaled.',f)};
    dphase=referenceValues(z.'-h,referenceTable(q,1i*s,P));
    J{2}=nuisance((a./noise).*dphase,f);
    dw=referenceValues(z.'-h,referenceTable(q,ds,P));
    J{3}=nuisance((a./noise).*dw,f);
    if ~isempty(osc)
        c=cos(osc(3)*t); sn=sin(osc(3)*t); oi=numel(J)+(1:3);
        J{oi(1)}=nuisance(U.*c',f); J{oi(2)}=nuisance(U.*sn',f);
        J{oi(3)}=nuisance(U.*(t.*(-osc(1)*sn+osc(2)*c))',f);
    end
    B=zeros(numel(r),numel(J));
    for k=1:numel(J), v=J{k}-sum(J{k}.*hh,2).*hh; B(:,k)=v(:); end
    scale=max(vecnorm(B),eps); A=B./scale; change=(pinv(A.'*A,1e-9)*(A.'*r(:)))./scale';
    alpha=min([1,fringe/(4*max(abs(change(1)),eps)),(pi/3)/max(abs(change(2)),eps),log(1.5)/max(abs(change(3)),eps)]);
    if ~isempty(osc), alpha=min([alpha,fringe/(4*max(norm(change(oi(1:2))),eps)), ...
            (pi/3)/max(abs(change(oi(3)))*max(abs(t)),eps)]); end
    residual=r; for k=1:numel(J), residual=residual-J{k}*change(k); end
    dh=sum(uh.*residual,2)./hnorm; dh=max(-fringe/4,min(fringe/4,dh));
    loss=sum(r.^2,'all'); accepted=false;
    for search=1:9
        sp=slope+alpha*change(1)/max(abs(t)); ph=phase+alpha*change(2); w=width*exp(alpha*change(3));
        oscTrial=osc; if ~isempty(osc), oscTrial=osc+alpha*change(oi); end
        if sp<=0 || (~isempty(oscTrial) && (oscTrial(3)<=0 || oscTrial(3)>=pi)), alpha=alpha/2; continue; end
        [qTrial,sTrial]=opticalSpectrum(P,step,lambda,w,ph); tr=referenceTable(qTrial,sTrial,P);
        zTrial=origin+t*sp+e+oscillation(t,oscTrial); hTrial=refineReferences(ref.raw,zTrial,h+alpha*dh,tr,2);
        rr=referenceResidual(ref.raw,zTrial,hTrial,tr)./noise;
        if sum(rr.^2,'all')<=loss
            slope=sp; phase=ph; width=w; h=hTrial; osc=oscTrial; accepted=true; break
        end
        alpha=alpha/2;
    end
    if ~accepted || max(abs(alpha*change))<1e-6, break; end
end
end

function J=nuisance(J,unitWave)
J=J-mean(J,2); J=J-sum(J.*unitWave,2).*unitWave;
end

function [e,ar,sigma,strong]=frameProfile(ref,line,h,tab,fringe,visible,e)
% 每一帧在已定标干涉模板上直接比较原强度。二阶自回归仅由当前扫描的光学位置估计，
% 可表达无时间相关的抖动与有时间相关的位移；未观测区只能作有条件的延拓。
cur=line+e; [r,amp,wave,slope]=referenceResidual(ref.raw,cur,h,tab);
base=mean(ref.raw-amp.*wave,2); ampW=amp./sqrt(ref.variance);
raw=(ref.raw-base)./sqrt(ref.variance); info=sum((ampW.*slope).^2,1)';
strong=visible & info>(12/fringe)^2;
score=sum((ampW.*slope).*(r./sqrt(ref.variance)),1)';
zScore=e; zScore(strong)=e(strong)+score(strong)./info(strong);
sample=zScore(strong);
if isempty(sample), e(:)=0; ar=[0,0];sigma=0;return; end
sigma0=max(1.4826*median(abs(sample-median(sample))),median(1./sqrt(info(strong))));
sigma0=max(sigma0,eps(fringe));
n=numel(line); grid=(-40:40)'*fringe/80;
% 网格只用于分隔亮暗条纹的相位分支。各分支先独立连续拟合，避免计数噪声很小时
% 仅凭哪个极小值恰巧离网格节点近就选错相位。
cost=zeros(numel(grid),n);
for j=1:numel(grid)
    f=referenceValues((line+e).'+grid(j)-h,tab);
    cost(j,:)=sum((raw-ampW.*f).^2,1);
end
[centers,loss,variance]=continuousBranches(cost,grid,e,line,h,tab,ampW,raw);
% 相近相位的参考像素会重复反映同一模板误差。支路判别采用参考灰度相关矩阵的有效秩，
% 对超出读数噪声、且不能由一阶位移解释的共同失配修正似然温度，仅用于初始化。
rr=r./sqrt(ref.variance); firstOrder=(score./max(info,eps)).';
misfit=rr-(ampW.*slope).*firstOrder;
sn=ref.raw-mean(ref.raw,2); sn=sn./max(vecnorm(sn,2,2),eps);
gram=sn.'*sn; effectiveCount=trace(gram)^2/max(sum(gram.^2,'all'),eps);
temperature=max(1,sum(misfit.^2,1)/size(sn,1))*size(sn,1)/effectiveCount;
loss=loss./temperature; variance=variance.*temperature;
% 当参与观测的参考强度只含同一相位，局部相移不能独立判别正反分支。
% 参考波形及其正交导数的二维 Gram 行列式衡量当前帧的相位多样性。
aa=ampW.*wave; bb=ampW.*slope*(fringe/(2*pi));
A=sum(aa.^2,1);B=sum(bb.^2,1);AB=sum(aa.*bb,1);
diversity=max(0,4*(A.*B-AB.^2)./max((A+B).^2,realmin));
first=selectBranch(centers,loss,variance,e.*diversity',ones(n,1)/sigma0^2);
ar=[0,0]; ids=find(strong(3:end)&strong(2:end-1)&strong(1:end-2))+2;
if numel(ids)>=8
    X=[first(ids-1),first(ids-2)]; y=first(ids);
    % 用一次 Tikhonov 修正降低有限样本的系数方差；约束外推状态不发散。
    ridge=trace(X.'*X)/max(1,numel(ids));
    ar=((X.'*X+max(ridge,eps^2)*eye(2))\(X.'*y)).';
    poles=roots([1,-ar]); poles=poles./max(1,abs(poles)); den=real(poly(poles)); ar=-den(2:end);
    innovation=y-X*ar';sigma=1.4826*median(abs(innovation-median(innovation)));
else
    sigma=sigma0;
end
sigma=max(sigma,median(1./sqrt(info(strong))));
R=eye(n); R(2:n,1:n-1)=R(2:n,1:n-1)-ar(1)*eye(n-1);
R(3:n,1:n-2)=R(3:n,1:n-2)-ar(2)*eye(n-2);
Q=(R.'*R)/max(sigma^2,eps(fringe)^2); d=diag(Q);
e=first;
for pass=1:4
    for j=1:3
        ix=j:3:n; pred=e(ix)-(Q(ix,:)*e)./d(ix);
        e(ix)=selectBranch(centers(:,ix),loss(:,ix),variance(:,ix),pred,d(ix));
    end
end
% 低信息曝光不使用强度噪声决定位置。其条件均值由同一时间模型和有光区确定。
in=~strong;
if any(in), e(in)=-Q(in,in)\(Q(in,strong)*e(strong)); end
end

function [e,h,dslope]=coupledCorrection(ref,line,e,h,tab,fringe,ar,sigma,t)
% 在原始强度正规方程中消去各参考的背景、调制度与高度，并联合修正逐帧位移与平均步长。
n=numel(e); dslope=0; if sigma<=0, return; end
R=eye(n); R(2:n,1:n-1)=R(2:n,1:n-1)-ar(1)*eye(n-1);
R(3:n,1:n-2)=R(3:n,1:n-2)-ar(2)*eye(n-2); Q=(R'*R)/sigma^2;
X=[ones(n,1),t]; QX=Q*X; Qr=Q-QX*((X'*QX)\QX'); Qr=(Qr+Qr')/2;
basis=null(ones(1,n)); noise=sqrt(ref.variance);
for k=1:5
    [r,a,f,df]=referenceResidual(ref.raw,line+e,h,tab); r=r./noise;
    u=(a./noise).*df; f=f-mean(f,2); f=f./max(vecnorm(f,2,2),eps);
    up=nuisance(u,f); Ih=max(sum(up.^2,2),realmin); qh=up./sqrt(Ih);
    uf=u.*f; uh=u.*qh;
    G=diag(sum(u.^2,1))-u'*u/n-uf'*uf-uh'*uh; G=(G+G')/2;
    b=sum(u.*(r-qh.*sum(qh.*r,2)),1)';
    A=basis'*(G+Qr)*basis; v=basis'*(b-Qr*e);
    % 支持区以外的位置和近秩亏的相对平移由同一运动模型给出有限不确定度。
    dz=basis*(pinv(A,eps*max(size(A))*norm(A)) *v);
    dh=sum(up.*(u.*dz'-r),2)./Ih;
    scale=min(1,fringe/(5*max([abs(dz);abs(dh);eps])));
    before=sum(r.^2,'all')+e'*Qr*e; accept=false;
    for search=1:8
        ee=e+scale*dz; hh=h+scale*dh;
        rr=referenceResidual(ref.raw,line+ee,hh,tab)./noise;
        if sum(rr.^2,'all')+ee'*Qr*ee<=before, e=ee;h=hh;accept=true;break;end
        scale=scale/2;
    end
    if ~accept || max(abs(scale*dz))<1e-6, break; end
end
% 以广义最小二乘把更新精确分解为线性步长与零均值扰动，分解前后拟合位置相同（至公共原点）。
beta=(X'*QX)\(QX'*e); dslope=beta(2); e=e-X*beta; h=h-beta(1);
end

function [centers,loss,variance]=continuousBranches(cost,grid,offset,line,h,tab,amp,raw)
n=numel(line); pick=cost<[inf(1,n);cost(1:end-1,:)] & cost<=[cost(2:end,:);inf(1,n)];
count=sum(pick,1); modes=max(count); centers=zeros(modes,n); loss=inf(modes,n); variance=ones(modes,n);
[row,col]=find(pick); rank=cumsum(pick,1);
ord=rank(sub2ind(size(pick),row,col)); origin=nan(modes,n);
origin(sub2ind(size(origin),ord,col))=grid(row)+offset(col);
delta=grid(2)-grid(1);
for j=1:modes
    ix=find(isfinite(origin(j,:))); x=origin(j,ix); nominal=line(ix)';
    for it=1:5
        [f,der]=referenceValues(nominal+x-h,tab); U=amp.*der;
        rr=raw(:,ix)-amp.*f; I=sum(U.^2,1);
        move=sum(U.*rr,1)./max(I,realmin);
        next=min(origin(j,ix)+delta,max(origin(j,ix)-delta,x+move));
        done=max(abs(next-x))<1e-8; x=next; if done, break; end
    end
    [f,der]=referenceValues(nominal+x-h,tab);
    rr=raw(:,ix)-amp.*f; I=sum((amp.*der).^2,1);
    centers(j,ix)=x; loss(j,ix)=sum(rr.^2,1);
    variance(j,ix)=1./max(I,realmin);
end
best=min(loss,[],1); dispersion=max(1,best/max(1,size(raw,1)-1));
loss=(loss-best)./dispersion; variance=variance.*dispersion;
end

function e=selectBranch(centers,loss,variance,prior,precision)
pvar=1./precision(:)';
objective=loss+(centers-prior(:)').^2./(variance+pvar);
[~,idx]=min(objective,[],1); coordinate=idx+(0:numel(idx)-1)*size(centers,1);
x=reshape(centers(coordinate),[],1); v=reshape(variance(coordinate),[],1);
e=prior(:)+(x-prior(:))./(1+v.*precision(:));
end

% 以下为参考块抽样、模板插值及全场像素求解子程序。

function ref = samplePatch(cube,shape,limit)
% 在中心的两侧成对采样。任一邻点跨过台阶或饱和时，整对都不加入平均。
count = 24; n = size(cube,1);
radius = min(2,max(1,floor(min(shape)/(2*count))));
pick = @(len) unique(min(max(floor(((0:count-1)+.5)*len/count),radius),len-1-radius))+1;
[col,row] = ndgrid(pick(shape(2)),pick(shape(1)));
idx = sub2ind(shape,row(:),col(:));
center = double(cube(:,idx)).';
if limit==255, floorSigma=.22; else, floorSigma=1; end
unclipped = max(center,[],2)<limit;
ac = center-mean(center,2);
cn = sqrt(max(sum(ac.^2,2),1e-12));
raw = center; samples = ones(numel(idx),1);
for dy = 0:radius
    for dx = -radius:radius
        if dy==0 && dx<=0, continue; end
        offset = dy+dx*shape(1);
        plus = double(cube(:,idx+offset)).';
        minus = double(cube(:,idx-offset)).';
        a = plus-mean(plus,2); b = minus-mean(minus,2);
        r1 = sum(ac.*a,2)./(cn.*sqrt(max(sum(a.^2,2),1e-12)));
        r2 = sum(ac.*b,2)./(cn.*sqrt(max(sum(b.^2,2),1e-12)));
        use = (max(plus,[],2)<limit) & (max(minus,[],2)<limit) & r1>.65 & r2>.65;
        raw(use,:) = raw(use,:)+(plus(use,:)+minus(use,:));
        samples(use) = samples(use)+2;
    end
end
raw = raw./samples;
tail = min(12,max(4,floor(n/6)));
edges = [diff(raw(:,1:tail),1,2),diff(raw(:,end-tail+1:end),1,2)];
sigma = max(median(abs(edges-median(edges,2)),2)/.95387255,floorSigma./sqrt(samples));
use = unclipped & (max(raw,[],2)-min(raw,[],2)).^2>36*sigma.^2;
if nnz(use)<24, use=unclipped; end
assert(nnz(use)>=16,'v8_3:PatchReferences','有效、未饱和的对称参考块少于 16 个。');
ref = struct('raw',raw(use,:),'variance',sigma(use).^2);
end

function visible = photonSupport(ref)
env = abs(analyticRows(ref.raw-median(ref.raw,2)));
lit = sum(env>4.5*sqrt(ref.variance) & env>.035*max(env,[],2),1).' >= max(6,floor(.02*size(env,1)));
% 边界之外按 false 处理。先闭合三个曝光内的缺口，再去掉孤立短段。
lit = conv(double(lit),ones(3,1),'same')>0;
lit = conv(double(lit),ones(3,1),'same')==3;
lit = conv(double(lit),ones(5,1),'same')==5;
visible = conv(double(lit),ones(5,1),'same')>0;
end

function [lo,hi] = contiguousBand(power,peak,fraction)
threshold=fraction*power(peak); lo=peak; hi=peak;
while lo>1 && power(lo-1)>=threshold, lo=lo-1; end
while hi<numel(power) && power(hi+1)>=threshold, hi=hi+1; end
end

function tab = referenceTable(q,source,period)
% 参考集采用 4096 点整周期表。波形与一阶导数各用自己的端点斜率作 Hermite 插值。
N=4096; bins=roundEven(q*period/(2*pi)); omega=bins*(2*pi/period);
packed=complex(zeros(N,1)); packed(bins+1)=source;
g=real(ifft(packed))*N;
packed(bins+1)=1i*omega.*source; dg=real(ifft(packed))*N;
packed(bins+1)=-omega.^2.*source; d2g=real(ifft(packed))*N;
tab=struct('g',[g;g(1)],'dg',[dg;dg(1)],'d2g',[d2g;d2g(1)],'dt',period/N,'period',period,'size',N);
end

function [f,g] = referenceValues(d,tab)
u=mod(d,tab.period)/tab.dt; i=mod(floor(u),tab.size)+1; a=u-floor(u);
a2=a.^2; a3=a2.*a;
h00=2*a3-3*a2+1; h10=(a3-2*a2+a)*tab.dt;
h01=-2*a3+3*a2; h11=(a3-a2)*tab.dt;
f=h00.*tab.g(i)+h10.*tab.dg(i)+h01.*tab.g(i+1)+h11.*tab.dg(i+1);
if nargout>1
    g=h00.*tab.dg(i)+h10.*tab.d2g(i)+h01.*tab.dg(i+1)+h11.*tab.d2g(i+1);
end
end

function [residual,amp,g,dg] = referenceResidual(raw,axis,h,tab)
[g,dg]=referenceValues(axis.'-h,tab);
gc=g-mean(g,2);
amp=sum(gc.*(raw-mean(raw,2)),2)./max(sum(gc.^2,2),1e-12);
base=mean(raw,2)-amp.*mean(g,2);
residual=raw-(base+amp.*g);
end

function h = refineReferences(raw,axis,h,tab,iterations)
for j=1:iterations
    [r,amp,g,dg]=referenceResidual(raw,axis,h,tab);
    gc=g-mean(g,2); jac=-amp.*dg;
    jac=jac-mean(jac,2)-(sum(jac.*gc,2)./max(sum(gc.^2,2),1e-12)).*gc;
    delta=sum(jac.*r,2)./(sum(jac.^2,2)+1e-12);
    delta=min(.05,max(-.05,delta)); h=h+delta;
    if max(abs(delta))<1e-7, break; end
end
end

function z = analyticRows(raw)
% 构造正频解析信号。偶数帧保留 Nyquist 项，奇数帧不补伪频点。
n = size(raw,2);
mult = zeros(1,n); mult(1) = 1;
mult(2:floor((n+1)/2)) = 2;
if mod(n,2)==0, mult(n/2+1)=1; end
z = ifft(fft(raw,[],2).*mult,[],2);
end

function result=roundEven(v)
% 半整数取最近的偶数，保持两种语言在级次边界的舍入一致。
result=round(v); tie=(abs(v-fix(v))==.5)&(mod(abs(result),2)==1);
result(tie)=result(tie)-sign(v(tie));
end

function [wave,der,sample,delay] = fringeField(axis,height,q,s)
sample = exp(1i*axis*q.'); delay = exp(-1i*height*q.');
coefficient = delay.*s.';
wave = real(coefficient*sample.'); wave = wave-mean(wave,2);
if nargout>1, der = real((coefficient.*(1i*q.'))*sample.'); end
end

function a = amplitude(wave,raw)
a = sum(wave.*raw,2)./max(sum(wave.^2,2),1e-14);
end

function gram = realGram(sample,weighted,symmetricWeighted)
% 把复谱的 Hermitian 与对称二次型拼成实部、虚部的联合正规矩阵。
herm = (sample'*sample).*weighted;
sym = (sample.'*sample).*symmetricWeighted;
cross = -imag(herm+sym);
gram = .5*[real(herm+sym),cross;cross.',real(herm-sym)];
end

function [coupling,gram,score] = spectrumNormal(sample,delay,weight,residual,slope,wu,hu)
% Schur 补按背景、调制度幅值、静态高度依次投影消元。
n = size(sample,1); weighted = weight.*delay;
gram = realGram(sample,weighted'*weighted,weighted.'*weighted);
coupling = (slope.'*weighted).*sample;
for j=1:3
    if j==1
        projected = weighted.*(sum(sample,1)/sqrt(n));
        component = slope/sqrt(n);
    else
        if j==2, u=wu; else, u=hu; end
        projected = weighted.*(u*sample);
        component = slope.*u;
    end
    columns = [real(projected),-imag(projected)];
    gram = gram-columns.'*columns;
    coupling = coupling-component.'*projected;
end
coupling = [real(coupling),-imag(coupling)];
rhs = sum(weighted.*(residual*sample),1).'; score = [real(rhs);-imag(rhs)];
gram=(gram+gram.')/2;
end


function [qcRadPerUm,commonK0RadPerUm,validCount]=high2gCommonQ(x,stepUm,maximum)
% 复现 D:\FDA_metro 中 high2g 全帧（不裁窗）自动公共 K0 估计（spectrum.py / engine.py / high2g.py）。
% x 为 n×P 的列优先强度矩阵（每列为一个像素的完整扫描序列），stepUm 单位为 um。
[n,totalPx]=size(x);
bins=(2:floor(n/2)-1).';
nBins=numel(bins);
assert(n>=10 && nBins>=3,'v8_3:High2GFrames','帧数不足，无法计算 high2g 公共 K0。');
modulation=7;
windowSize=3;
blockSize=2048;
threshold=16*(modulation*maximum/100)^2;
halfN=floor(n/2);
frameIdx=(0:n-1).';
binRows=bins+1;
rowIdx=(1:nBins).';
extent=min(windowSize,nBins-1);
sumPeakBin=0;
validCount=0;

% 按 2048 像素分块执行 FFT 与 float32 功率带检验，控制整幅实测图像的峰值内存。
for startCol=1:blockSize:totalPx
    stopCol=min(totalPx,startCol+blockSize-1);
    p=stopCol-startCol+1;
    block=double(x(:,startCol:stopCol));
    ac=block-mean(block,1);
    ft0=fft(ac,[],1);
    [~,maxIdx]=max(abs(ft0(binRows,:)),[],1);
    carrierBins=reshape(bins(maxIdx),1,p);
    lag=max(1,floor(n./(2*carrierBins)+0.5));
    peakFrames=zeros(1,p);
    uniqueLags=unique(lag);
    for u=1:numel(uniqueLags)
        delay=uniqueLags(u);
        sel=(lag==delay);
        [~,pk]=max(block(delay+1:n,sel)-block(1:n-delay,sel),[],1);
        peakFrames(sel)=(pk-1)+delay;
    end
    % 循环移位将半周期差分峰对齐到 floor(n/2)，与 prepare_signals 保持一致。
    sampleIdx=mod(frameIdx+peakFrames-halfN,n)+1;
    shifted=block(sampleIdx+(0:p-1)*n);
    specFull=conj(fft(shifted,[],1));
    spec=specFull(binRows,:);
    power=single(real(spec).^2+imag(spec).^2);

    good=isfinite(power)&(double(power)>threshold);
    masked=power;
    masked(~good)=single(0);
    [~,peak]=max(masked,[],1);
    colBase=(0:p-1)*nBins;
    peakValid=good(peak+colBase);

    % 非严格功率带模式下，按主峰左右最多 windowSize 个正功率邻点扩展拟合区间。
    goodWin=isfinite(power)&(power>single(0));
    left=peak;
    right=peak;
    for dirStep=[-1,1]
        alive=peakValid;
        edge=peak;
        for dist=1:extent
            cand=peak+dirStep*dist;
            inBounds=alive&(cand>=1)&(cand<=nBins);
            if ~any(inBounds),break;end
            cols=find(inBounds);
            ok=goodWin(cand(cols)+colBase(cols));
            alive=false(1,p);
            alive(cols(ok))=true;
            edge(alive)=cand(alive);
        end
        if dirStep<0,left=edge;else,right=edge;end
    end

    valid=peakValid&((right-left)>=2)&(peak>left)&(peak<right)&~any(block>=maximum,1);
    if any(valid)
        inWin=(rowIdx>=left)&(rowIdx<=right)&valid;
        w=zeros(nBins,p,'single');
        w(inWin)=power(inWin);
        xw=single(bins-reshape(bins(left),1,p));
        s0=sum(w,1);
        s1=sum(w.*xw,1);
        s2=sum(w.*xw.*xw,1);
        valid=valid&((s0.*s2-s1.*s1)>single(0));
    end

    if any(valid)
        vCols=find(valid);
        vPeak=peak(vCols);
        baseIdx=vPeak+(vCols-1)*nBins;
        pL=power(baseIdx-1);
        pC=power(baseIdx);
        pR=power(baseIdx+1);
        denom=single(2)*(pL+pR-single(2)*pC);
        keep=denom~=single(0);
        if any(keep)
            pb=double(reshape(bins(vPeak(keep)),1,[]))+double((pL(keep)-pR(keep))./denom(keep));
            sumPeakBin=sumPeakBin+sum(pb);
            validCount=validCount+numel(pb);
        end
    end
end

assert(validCount>0,'v8_3:NoValidHigh2GPixels','high2g 前端未找到有效像素，无法计算公共 K0。');
carrier=sumPeakBin/validCount;
% high2g 界面公共 K0 为光学波数 (rad/um)，反射干涉强度随位移的轴向角频率为 qc = 2*K0。
commonK0RadPerUm=carrier*pi/(n*stepUm);
qcRadPerUm=2*commonK0RadPerUm;
end


function [islands,litStrict,litClosed,detectMeta]=detectStrongIslands(ref,visible)
% 三级暗区与连通性判定：
% 1）帧级严格包络门控切分连续暗区（>= 4 帧连续暗帧）；
% 2）像素-帧跨切口重叠检查：若某切口 +-2 帧内缺少足够多同时强亮的共同桥接像素，直接切开；
% 3）双峰台阶弱颈部检查：若同一亮段内参考像素包络峰呈双峰分离（峰距 >= 15 帧）且两侧同时强亮帧不超过 2 帧，按谷底切开。
env=abs(analyticRows(ref.raw-median(ref.raw,2)));
p=size(env,1);
sigmaR=sqrt(ref.variance);
minPx=max(6,floor(0.02*p));
strongMask=(env>6*sigmaR) & (env>0.08*max(env,[],2));
litStrict=(sum(strongMask,1).' >= minPx) & visible(:);
closed=conv(double(litStrict),ones(3,1),'same')>0;
litClosed=conv(double(closed),ones(3,1),'same')==3;
rawSegs=maskToRuns(litClosed);
baseIslands={};
for i=1:size(rawSegs,1)
    if rawSegs(i,2)-rawSegs(i,1)+1 >= 6
        if ~isempty(baseIslands) && rawSegs(i,1)-baseIslands{end}(end)-1 < 4
            baseIslands{end}=baseIslands{end}(1):rawSegs(i,2);
        else
            baseIslands{end+1}=rawSegs(i,1):rawSegs(i,2); %#ok<AGROW>
        end
    end
end

splitReason='single_connected';
if numel(baseIslands) >= 2
    splitReason='dark_gap';
end

% 第二级：像素-帧跨切口重叠检查（捕获无全黑帧但前后像素互不重叠的临界断层）
bridgeIslands={};
for i=1:numel(baseIslands)
    seg=baseIslands{i};
    if numel(seg) < 12
        bridgeIslands{end+1}=seg; %#ok<AGROW>
        continue;
    end
    cuts=[];
    for k=seg(6):seg(end-6)
        leftLit=any(strongMask(:,max(seg(1),k-2):k),2);
        rightLit=any(strongMask(:,k+1:min(seg(end),k+3)),2);
        if nnz(leftLit & rightLit) < minPx
            cuts(end+1)=k; %#ok<AGROW>
        end
    end
    if isempty(cuts)
        bridgeIslands{end+1}=seg; %#ok<AGROW>
    else
        if strcmp(splitReason,'single_connected'), splitReason='pixel_bridge_cut'; end
        keepEdge=true(1,numel(seg)-1);
        keepEdge(cuts-seg(1)+1)=false;
        starts=[1,find(~keepEdge)+1];
        ends=[find(~keepEdge),numel(seg)];
        for j=1:numel(starts)
            sub=seg(starts(j)):seg(ends(j));
            if numel(sub) >= 6
                bridgeIslands{end+1}=sub; %#ok<AGROW>
            end
        end
    end
end

% 第三级：双峰台阶弱颈部检查（同一亮段内若共同强条纹重叠帧不超过 2 帧，按两侧强亮占比谷底切开）
islands={};
queue=bridgeIslands;
minSharedNeck=Inf;
while ~isempty(queue)
    seg=queue{1};
    queue(1)=[];
    if numel(seg) < 16
        islands{end+1}=seg; %#ok<AGROW>
        continue;
    end
    [pkVal,pkIdx]=max(env(:,seg),[],2);
    pkGlobal=reshape(seg(pkIdx),[],1);
    validPx=(pkVal > 6*sigmaR) & (max(env,[],2) <= 1.25*pkVal);
    if nnz(validPx) < 16
        islands{end+1}=seg; %#ok<AGROW>
        continue;
    end
    pks=sort(pkGlobal(validPx));
    gaps=diff(pks);
    [maxGap,gapIdx]=max(gaps);
    if maxGap < 15
        islands{end+1}=seg; %#ok<AGROW>
        continue;
    end
    splitFrame=0.5*(pks(gapIdx)+pks(gapIdx+1));
    pLeft=validPx & (pkGlobal <= splitFrame);
    pRight=validPx & (pkGlobal > splitFrame);
    if nnz(pLeft) < 8 || nnz(pRight) < 8
        islands{end+1}=seg; %#ok<AGROW>
        continue;
    end
    minSideL=max(4,floor(0.15*nnz(pLeft)));
    minSideR=max(4,floor(0.15*nnz(pRight)));
    cntL=sum(strongMask(pLeft,seg),1);
    cntR=sum(strongMask(pRight,seg),1);
    sharedFrames=nnz((cntL >= minSideL) & (cntR >= minSideR));
    minSharedNeck=min(minSharedNeck,sharedFrames);
    if sharedFrames <= 2
        fracL=cntL/nnz(pLeft);
        fracR=cntR/nnz(pRight);
        medL=median(pkGlobal(pLeft));
        medR=median(pkGlobal(pRight));
        inBetween=(seg >= ceil(medL)) & (seg <= floor(medR));
        if any(inBetween)
            [~,relMin]=min(abs(fracL(inBetween)-fracR(inBetween)) + 0.25*(fracL(inBetween)+fracR(inBetween)));
            btFrames=seg(inBetween);
            cutFrame=btFrames(relMin);
        else
            cutFrame=floor(splitFrame);
        end
        leftSub=seg(seg <= cutFrame);
        rightSub=seg(seg > cutFrame);
        if numel(leftSub) >= 6 && numel(rightSub) >= 6
            if strcmp(splitReason,'single_connected'), splitReason='weak_neck_overlap'; end
            queue=[{leftSub,rightSub},queue]; %#ok<AGROW>
            continue;
        end
    end
    islands{end+1}=seg; %#ok<AGROW>
end

if numel(islands) >= 2
    s0=cellfun(@(c) c(1),islands);
    [~,ord]=sort(s0);
    islands=islands(ord);
end
detectMeta=struct('splitReason',splitReason,'baseIslandCount',numel(baseIslands), ...
    'finalIslandCount',numel(islands),'minSharedNeckFrames',minSharedNeck);
end

function runs=maskToRuns(mask)
mask=logical(mask(:));
edges=find(diff([false;mask;false])~=0);
if isempty(edges)
    runs=zeros(0,2);
    return
end
runs=reshape(edges,2,[]).';
runs(:,2)=runs(:,2)-1;
end

function [br,state]=bridgeIslandInit(ref,rawIslands,litStrict,litClosed,step,lambda,qc,detectMeta)
% 对被暗区或像素-帧不重叠颈部隔开的多个条纹孤岛分别运行局部 opticalClock，
% 剔除尾端整周期跳变帧后，暗区严格按名义步长 step 锚定各孤岛均值。
[p,n]=size(ref.raw);
wavePeriod=2*pi/qc;
env=abs(analyticRows(ref.raw-median(ref.raw,2)));
excess=max(env.^2-4*ref.variance,0);
mRaw=numel(rawIslands);
energy=zeros(p,mRaw);
for m=1:mRaw
    energy(:,m)=sum(excess(:,rawIslands{m}),2);
end
[bestE,owner]=max(energy,[],2);
totalE=sum(energy,2);
owner(totalE<=0 | bestE < 0.75*totalE)=0;

baseWidth=initialBandwidth(ref.raw,step,lambda);
pad=8;
cores={};
coreZ={};
pxGroups={};
bws=[];
phs=[];
dynFlags=[];
slipped=[];

for m=1:mRaw
    seg=rawIslands{m};
    px=find(owner==m);
    if numel(px) < 8, continue; end
    % 为局部 opticalClock 提供两侧缓冲暗尾，同时用 boundLo..boundHi 严格保证各孤岛核心帧互不重叠。
    boundLo=1;
    boundHi=n;
    if m>1
        boundLo=floor(0.5*(rawIslands{m-1}(end)+seg(1)))+1;
    end
    if m<mRaw
        boundHi=floor(0.5*(seg(end)+rawIslands{m+1}(1)));
    end
    lo=max(1,seg(1)-pad);
    hi=min(n,seg(end)+pad);
    win=lo:hi;
    if numel(win) < 16, continue; end
    inOwned=(win(:) >= boundLo) & (win(:) <= boundHi);
    subRef=struct('raw',ref.raw(px,win),'variance',ref.variance(px));
    subVis=litClosed(win) & inOwned;
    if nnz(subVis) < 6, continue; end
    try
        [zLoc,stLoc]=opticalClock(subRef,step,lambda,baseWidth,subVis);
    catch err
        % 仅略过可预期的局部观测不足，代码或尺寸异常应保留原始堆栈。
        if ~ismember(err.identifier,{'v8_3:Spectrum','v8_3:WeakSignal','v8_3:Reference','v8_3:Band'})
            rethrow(err);
        end
        continue;
    end
    inCore=litStrict(win) & inOwned & stLoc.observed(:);
    if nnz(inCore) < 6
        inCore=litStrict(win) & inOwned;
    end
    if nnz(inCore) < 6, continue; end
    tLoc=(win(:)-1);
    idxCore=find(inCore);
    [aFit,bFit]=robustLineFit(tLoc(idxCore),zLoc(idxCore),wavePeriod);
    res=zLoc(idxCore)-(aFit+bFit*tLoc(idxCore));
    medR=median(res);
    madR=max(1.4826*median(abs(res-medR)),0.005);
    gate=max(4.5*madR,0.35*wavePeriod);
    keepMask=false(numel(win),1);
    keepLocal=abs(res-medR)<=gate;
    slipped=[slipped; win(idxCore(~keepLocal)).']; %#ok<AGROW>
    keepMask(idxCore(keepLocal))=true;
    % 仅保留剔除跳变尾帧后最长的单段连续强条纹核，避免孤立尾端碎片混入桥接。
    runs=maskToRuns(keepMask);
    if isempty(runs), continue; end
    [~,bestRun]=max(runs(:,2)-runs(:,1));
    locIdx=(runs(bestRun,1):runs(bestRun,2)).';
    if numel(locIdx) < 6, continue; end
    cores{end+1}=win(locIdx).'; %#ok<AGROW>
    coreZ{end+1}=zLoc(locIdx); %#ok<AGROW>
    pxGroups{end+1}=px; %#ok<AGROW>
    bws(end+1)=stLoc.bandwidth; %#ok<AGROW>
    phs(end+1)=stLoc.phase; %#ok<AGROW>
    dynFlags(end+1)=stLoc.motion.dynamic || ~isempty(stLoc.motion.periodicCoefficients); %#ok<AGROW>
end

M=numel(cores);
if M < 2
    br=struct('applied',false);
    state=[];
    return;
end

% 记录初始岛内合并斜率与标准误作诊断，跨暗区严格使用名义步长 step（不加跨岛正弦外推）。
tcAll=[]; zcAll=[];
for m=1:M
    tm=cores{m}-1;
    zm=coreZ{m};
    tcAll=[tcAll; tm-mean(tm)]; %#ok<AGROW>
    zcAll=[zcAll; zm-mean(zm)]; %#ok<AGROW>
end
dWithin=sum(tcAll.*zcAll)/max(sum(tcAll.^2),realmin);
rLin=zcAll-dWithin*tcAll;
dof=max(1,numel(tcAll)-M-1);
seWithin=sqrt((sum(rLin.^2)/dof)/max(sum(tcAll.^2),realmin));

dBar=step;
tGrid=(0:n-1).';
trend=dBar*tGrid;
zFull=trend;
nAct=sum(cellfun(@numel,cores));
C=zeros(nAct,M);
cursor=0;
activeFrames=[];
for m=1:M
    cm=cores{m};
    cnt=numel(cm);
    zFull(cm)=coreZ{m}-mean(coreZ{m}-trend(cm));
    activeFrames=[activeFrames; cm]; %#ok<AGROW>
    C(cursor+1:cursor+cnt,m)=1;
    cursor=cursor+cnt;
end
[activeFrames,ord]=sort(activeFrames);
C=C(ord,:);
C=C./max(vecnorm(C,2,1),eps);
islandBasis=null(C.');
assert(~isempty(islandBasis),'v8_3:BridgeDegenerate','孤岛桥接约束后缺少可更新自由度。');

br=struct('applied',true,'islandCount',M,'interIslandMode','nominal_step_anchored', ...
    'splitReason',detectMeta.splitReason,'minSharedNeckFrames',detectMeta.minSharedNeckFrames, ...
    'cores',{cores},'activeFrames',activeFrames,'bridgeStepNm',1000*dBar, ...
    'withinStepNm',1000*dWithin,'withinStepSeNm',1000*seWithin,'slippedFrames',sort(slipped.'));
state=struct('pxGroups',{pxGroups},'islandConstraint',C,'islandBasis',islandBasis,'zFull',zFull, ...
    'bandwidth',median(bws),'phase',angle(sum(exp(1i*phs))),'dynamic',any(dynFlags));
end

function [a,b]=robustLineFit(t,z,wavePeriod)
% 以中位数斜率初始化并执行 IRLS Huber 直线拟合，防止孤岛极尾端单帧跳级拉偏直线。
tc=t-median(t);
m=numel(tc);
b=median(diff(z)./max(diff(t),1));
a=median(z-b*tc);
scaleFloor=max(wavePeriod/40,1e-4);
for it=1:6
    r=z-(a+b*tc);
    s=max(1.4826*median(abs(r-median(r))),scaleFloor);
    cut=1.345*s;
    w=min(1,cut./max(abs(r),realmin));
    X=[ones(m,1),tc];
    coef=(X.'*(w.*X))\(X.'*(w.*z));
    a=coef(1); b=coef(2);
end
a=a-b*median(t);
end
