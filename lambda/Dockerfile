FROM public.ecr.aws/lambda/python:3.13
COPY lambda/requirements-lambda.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-lambda.txt
COPY check_lock.py lambda/lambda_function.py ./
RUN python -c "import lambda_function"
CMD ["lambda_function.lambda_handler"]
