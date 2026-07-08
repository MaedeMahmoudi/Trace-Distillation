import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import Accuracy, AverageMeter, Hook
from baseDistiller import BaseDistiller

class TraceDistiller(BaseDistiller):
    def __init__(self, alpha, studentLayers=[-2], teacherLayers=[-2]):
        super(TraceDistiller, self).__init__()
        self.alpha = alpha
        self.studentLayers = studentLayers
        self.teacherLayers = teacherLayers
        self.n_layers = len(studentLayers)
        self.studentHooks = [Hook() for _ in range(self.n_layers)]
        self.teacherHooks = [Hook() for _ in range(self.n_layers)]

    def _trace(self, x):
        # x: (Batch, Features)
        # محاسبه‌ی اثر ماتریس هم‌بستگی: Trace(X^T X) = ||X||_F^2
        return torch.sum(x ** 2, dim=1)  # (Batch,)

    def _td_loss(self, student_act, teacher_act):
        s_trace = self._trace(student_act)
        t_trace = self._trace(teacher_act)
        return F.mse_loss(s_trace, t_trace)

    def train_step(self, student, teacher, dataloader, optimizer, objective, distillObjective, OneHot=False):
        student.train()
        teacher.eval()

        for i in range(self.n_layers):
            if not self.studentHooks[i].hooked():
                self._setHook(self.studentHooks[i], student, self.studentLayers[i])
            if not self.teacherHooks[i].hooked():
                self._setHook(self.teacherHooks[i], teacher, self.teacherLayers[i])

        device = next(student.parameters()).device
        accuracy = Accuracy(OH=OneHot)
        lossMeter = AverageMeter()
        accMeter = AverageMeter()

        for _, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)

            sLogits = student(data)
            tLogits = teacher(data).detach()

            sActs = [hook.val() for hook in self.studentHooks]
            tActs = [hook.val() for hook in self.teacherHooks]

           
            td_loss = 0
            for s_act, t_act in zip(sActs, tActs):
                s_flat = s_act.view(s_act.size(0), -1)
                t_flat = t_act.view(t_act.size(0), -1)
                td_loss += self._td_loss(s_flat, t_flat)

            hard_loss = objective(F.log_softmax(sLogits, dim=1), target)

            optimizer.zero_grad()
            batchLoss = (1 - self.alpha) * td_loss + self.alpha * hard_loss
            batchLoss.backward()
            optimizer.step()

            lossMeter.update(batchLoss.item(), n=len(data))
            accMeter.update(accuracy(F.softmax(sLogits, dim=1), target), n=len(data))

        return {'Train/Loss': lossMeter.avg,
                'Train/Accuracy': accMeter.avg}
