# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Base commune des toiles : lieu et type du calcul, et le bruit déduit d'un lien.

Conventions : double précision partout ; le calcul se fait sur la carte graphique si elle est visible, sinon sur le
processeur.
"""
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def ded(c, tau):
    """Le bruit déduit : ramène c vers zéro de tau, puis ramène l'échelle restante à un. tau est plafonné à 0,95."""
    tau = torch.clamp(tau, max=0.95)
    return torch.sign(c) * torch.clamp(c.abs() - tau, min=0.0) / (1.0 - tau)
