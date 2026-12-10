"""Вспомогательные функции для анализа A/B-теста."""
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep


def srm_check(n_a: int, n_b: int, expected=(0.5, 0.5)):
    """Проверка Sample Ratio Mismatch критерием хи-квадрат."""
    total = n_a + n_b
    exp = [total * expected[0], total * expected[1]]
    return stats.chisquare([n_a, n_b], f_exp=exp)


def proportion_test(x_a, n_a, x_b, n_b, alpha=0.05):
    """Z-тест для двух долей + ДИ для разности (B - A)."""
    z, p = proportions_ztest([x_b, x_a], [n_b, n_a])
    lo, hi = confint_proportions_2indep(x_b, n_b, x_a, n_a, method="wald", alpha=alpha)
    return {"p_a": x_a / n_a, "p_b": x_b / n_b, "diff": x_b / n_b - x_a / n_a,
            "z": z, "p_value": p, "ci_low": lo, "ci_high": hi}


def bootstrap_diff(a, b, stat=np.mean, n_boot=5000, alpha=0.05, seed=42):
    """Бутстрап-распределение разности статистики (B - A) и перцентильный ДИ."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(rng.choice(b, b.size)) - stat(rng.choice(a, a.size))
    ci = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return diffs, ci
