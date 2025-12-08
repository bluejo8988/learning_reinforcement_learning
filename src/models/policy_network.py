import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Union

class PolicyNetwork(nn.Module):
    def __init__(
        self,
        input_dims: int, # num_states
        output_dims: int, # num_actions
        num_nn_layers: int = 5, 
        dims_start: int = 128,
        dims_method: str = "constant",
        activation_fn = F.relu,
    ):
        super(PolicyNetwork, self).__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.num_nn_layers = num_nn_layers
        self.dims_start = dims_start
        self.dims_method = dims_method
        self.activation_fn = activation_fn
        
        self.halve = "halve"
        self.quarter = "quarter"
        self.constant = "constant"
        self.dims_methods = {
            self.halve,
            self.quarter,
            self.constant,
        }

        self.nn_layers: nn.ModuleList = nn.ModuleList()
        self._initialize_nn()


    def _validate_inputs(self) -> None:
        if self.dims_start <= 0 or self.num_nn_layers <= 0:
            raise Exception(
                f"Invalid int values in either dims_start: {self.dims_start} or num_nn_layers: {self.num_nn_layers}"
            )

        if self.dims_method not in self.dims_methods:
            raise Exception(f"Invalid dims_method: {self.dims_method}")

        if self.dims_method == self.halve:
            self.dims_divisor = 2
            dim_test = self.dims_start / (2 ** (self.num_nn_layers - 1)) # Check only non-output layers
            if int(dim_test) != dim_test:
                raise Exception(
                    f"Invalid start dimensions, dims_start: {self.dims_start} "
                    f"in combination with number of nn layers, num_nn_layers: {self.num_nn_layers}"
                )
        elif self.dims_method == self.quarter:
            self.dims_divisor = 4
            dim_test = self.dims_start / (4 ** (self.num_nn_layers - 1)) # Check only non-output layers
            if int(dim_test) != dim_test:
                raise Exception(
                    f"Invalid start dimensions, dims_start: {self.dims_start} "
                    f"in combination with number of nn layers, num_nn_layers: {self.num_nn_layers}"
                )
        else:
            self.dims_divisor = 1

    
    def _initialize_nn(self) -> None:
        self._validate_inputs()

        dims_in = self.input_dims
        dims_out = self.dims_start
        last_layer = self.num_nn_layers - 1

        for i in range(0, self.num_nn_layers):
            if i != last_layer:
                dims_out = int(dims_out / self.dims_divisor) if i > 0 else self.dims_start
                if i == 0: dims_in = self.input_dims
            else:
                dims_out = self.output_dims
            
            layer_i = nn.Linear(dims_in, dims_out)
            self.nn_layers.append(layer_i)
            dims_in = dims_out
            

    def forward(self, x: torch.Tensor) -> torch.Tensor:
   
        for i in range(self.num_nn_layers - 1):
            layer_i = self.nn_layers[i]
            x = self.activation_fn(layer_i(x))

        x = self.nn_layers[-1](x)
        # Use dim=0 for single (unbatched) input, which is likely for this exercise
        return F.softmax(x, dim=0)
