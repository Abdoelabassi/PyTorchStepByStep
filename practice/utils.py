def make_train_step(model, loss, optimizer):
    """ Performs a the training step"""

    def train_step(x, y):
        model.train()

        yhat = model(x)

        criterion = loss(yhat, y)

        criterion.backward()

        optimizer.step()

        optimizer.zero_grad()


        return criterion.item()



    return train_step()