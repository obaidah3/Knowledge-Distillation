# Knowledge-Distillation
Compressing a large ResNet-18 **teacher** into a tiny CNN **student** using Knowledge Distillation (KD). The project trains both models on CIFAR-10, sweeps the distillation hyperparameters (temperature `T` and weight `α`), and compares the models on accuracy, parameter count, model size, and inference time.
