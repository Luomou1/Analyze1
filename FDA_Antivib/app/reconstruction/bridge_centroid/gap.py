"""大台阶分离条纹段的严格帧间隔约束。内部单位为 μm。"""
import numpy as np
from scipy import linalg


class GapConstraints:
    """用暗区共同步长增量消去每个跨段等式，不给暗帧添加灰度观测。"""

    def __init__(self, initial, cores, step):
        self.step = step
        self.initial = initial
        self.gaps = []
        rows = []
        for left, right in zip(cores, cores[1:]):
            if right[0] <= left[-1]+1:
                continue
            # w[j] 是第 j 个间隔对两个波包平均扫描距离之差的贡献。
            # 左段内递增，经过两侧交界和暗区保持 1，右段内递减。
            gap = slice(left[-1], right[0])
            w = np.zeros(len(initial))
            w[left[:-1]] = np.arange(1, len(left))/len(left)
            w[gap] = 1.
            w[right[:-1]] = np.arange(len(right)-1, 0, -1)/len(right)
            self.gaps.append(gap)
            rows.append(w)
        if not rows:
            raise ValueError("严格间隔约束需要至少两段被暗区分开的有效条纹。")
        self.weights = np.stack(rows)
        self.count = np.array([g.stop-g.start for g in self.gaps])
        self.ends = np.array([g.stop for g in self.gaps])
        self.total = self.weights @ (step-initial)

        # 延用实测严格版的运动代价，只衡量对暗区初值的改动。
        # 恒定间隔没有可估的波动尺度，此时只执行精确等式。
        local = np.concatenate([initial[c[:-1]] for c in cores])
        sigma = 1.4826*np.median(np.abs(local-np.median(local)))
        self.scale = sigma*np.sqrt(self.count) if sigma > 0 else np.full(len(rows), np.inf)

    def adjust(self, steps):
        """每个缺口均匀分担剩余量，段内间隔及首尾预测不变。"""
        residual = self.weights @ (self.step-steps)
        for gap, change in zip(self.gaps, residual/self.count, strict=True):
            steps[gap] += change

    def seed_heights(self, heights, groups, cores):
        # 后续参考块与对应曝光同步改变初值，以保持初始光程差。
        if len(groups) != len(cores):
            raise ValueError("存在缺少有效参考块的独立条纹段。")
        seeded = heights.copy()
        for group, core in zip(groups, cores, strict=True):
            seeded[group] += self.total[self.ends <= core[0]].sum()
        return seeded

    def restrict(self, matrix, frames, ids):
        # 改变某个自由间隔时，同一等式中的缺口总位移随之反向改变。
        # 所有参与求解的曝光都位于缺口两侧，无需构建全扫描的稠密方阵。
        passed = frames[:, None] >= self.ends
        matrix -= passed @ self.weights[:, ids]

    def jacobian(self, ids, basis, r):
        derivative = -self.weights[:, ids]/self.scale[:, None]
        return linalg.solve_triangular(r.T, derivative.T, lower=True, check_finite=False).T @ basis.T

    def residual(self, steps):
        return np.array([(steps[g]-self.initial[g]).sum() for g in self.gaps])/self.scale

    def diagnostics(self, steps):
        error = self.weights @ (steps-self.step)
        if not np.allclose(error, 0., rtol=0., atol=1e-9):
            raise ValueError("跨段加权间隔未满足名义扫描尺度。")
        return [dict(firstFrame=int(g.start+1), lastFrame=int(g.stop+1),
                     count=int(g.stop-g.start),
                     adjustmentNm=float(1000*np.mean(steps[g]-self.initial[g])),
                     targetNm=float(1000*self.step*w.sum()), errorNm=float(1000*e))
                for g, w, e in zip(self.gaps, self.weights, error, strict=True)]
