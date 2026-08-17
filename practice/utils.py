import numpy as np



def make_train_step(model, loss, optimizer):
    """ Performs a the training step"""

    def perform_train_step(x, y):
        model.train()

        yhat = model(x)

        criterion = loss(yhat, y)

        criterion.backward()

        optimizer.step()

        optimizer.zero_grad()


        return criterion.item()



    return perform_train_step



def make_val_step(model, loss):

    def perform_val_step(x, y):

        model.eval()


        yhat = model(x)

        criterion = loss(yhat, y)

        return criterion.item()

    return perform_val_step




def mini_batch(data_loader, step):

    mini_batch_losses = []

    for x_batch, y_batch in data_loader:

        mini_batch_loss = step(x_batch, y_batch)
        mini_batch_losses.append(mini_batch_loss)


    loss = np.mean(mini_batch_losses)

    return loss





def random_split(X, y, ratio, bs=9):
    
    X_tensor = torch.as_tensor(X).float()
    y_tensor = torch.as_tensor(y)


    dataset = TensorDataset(X_tensor, y_tensor)
    n_total = len(dataset)

    n_train = int(n_total * ratio)
    n_val = n_total - n_train

    train_data, val_data = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_data, batch_size=bs)
    val_loader = DataLoader(val_data, batch_size=bs)

    return train_loader, val_loader