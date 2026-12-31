+++
category = "changes"
area = "validation"
+++

Recording a command on an ended pass, ending a pass twice, or ending a pass while another pass is open now invalidates the command encoder, and the error is returned by `CommandEncoder::finish`. Previously the error was raised immediately and the command encoder could stay valid. Using a pass after its command encoder is finished now always raises a validation error immediately.
