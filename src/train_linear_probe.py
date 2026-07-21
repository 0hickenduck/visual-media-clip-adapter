import sys
from train import main
if __name__ == '__main__':
    sys.argv[1:1] = ['--method', 'linear_probe']
    main()
