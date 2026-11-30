import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def metrics(labels, scores):

    diff = scores[labels == 1, None] - scores[labels == 0]
    return dict(auc=float((diff > 0).mean() + .5*(diff == 0).mean()),
                accuracy=float(((scores >= .5) == labels).mean()),
                loss=float(-np.mean(labels*np.log(scores)+(1-labels)*np.log1p(-scores))))


def fit(kind, x, y, train, val, test):
    init = np.random.default_rng(7)
    weights = init.normal(0, .3, (x.shape[1], 12))
    bias = np.zeros(12)
    out = init.normal(0, .2, 12)
    offset = 0.
    centers = x[init.choice(train, 12, replace=False)]
    def hidden(a):
        if kind == "MLP":
            return np.tanh(a @ weights + bias)
        return np.exp(-((a[:, None] - centers)**2).sum(2) / x.shape[1])
    best_loss = np.inf
    for epoch in range(1, 2001):
        h = hidden(x[train])
        error = (sigmoid(h @ out + offset) - y[train]) / len(train)
        if kind == "MLP":
            delta = error[:, None]*out*(1-h*h)
            weights -= .1*(x[train].T @ delta)
            bias -= .1*delta.sum(0)
        out -= .1*(h.T @ error)
        offset -= .1*error.sum()
        if epoch % 10 == 0:
            loss = metrics(y[val], sigmoid(hidden(x[val]) @ out + offset))["loss"]
            if loss < best_loss:
                best_loss = loss
                best = weights.copy(), bias.copy(), out.copy(), offset, epoch
    weights, bias, out, offset, epoch = best
    def predict(a):
        return sigmoid(hidden(a) @ out + offset)
    return predict, dict(epoch=epoch, validation=metrics(y[val],predict(x[val])), test=metrics(y[test],predict(x[test])))



