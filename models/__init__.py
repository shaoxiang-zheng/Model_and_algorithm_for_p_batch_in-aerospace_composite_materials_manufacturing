from models.model import Model
from models.model_plus import ModelPlus, Model1DPlus


def optimize_model(model_type, ins, slope, intercept, **params):
    """

    :param model_type:
    :param ins:
    :param slope:
    :param intercept:
    :param params:
    :return:
    """
    match model_type:
        case "Model":
            m = Model(ins.items, ins.capacity, slope, intercept, **params)
            m.optimize()
            return m
        case "ModelPlus":
            m = ModelPlus(ins.items, ins.capacity, slope, intercept, **params)
            m.optimize()
            return m
        case _:
            raise NotImplementedError("Only 'Model' and 'ModelPlus' are supported!")

