using static System.Math;

namespace _32_1_Ivanova_project1.NeuroNet
{
    class Neuron
    {
        private NeuronType type; // скрытый или выходной
        private double[] weights; // weights[0] - порог, weights[1..n] - веса входов
        private double[] inputs; // входы, их запоминаем для обратного прохода
        private double output; // выход нейрона y = f(s)
        private double derivative; // f'(s), она нужна для обучения скрытых слоёв

        private double a = 0.005d;

        // свойства: слой читает и меняет веса и входы, 
        // а выход и производную только читает (у них нет set). 
        public double[] Weights { get => weights; set => weights = value; }
        public double[] Inputs { get => inputs; set => inputs = value; }
        public double Output { get => output;}
        public double Derivative { get => derivative;}

        //Слой создаёт нейрон и передаёт ему массив весов 
        //(прочитанный из файла или случайный) и тип нейрона. 
        public Neuron(double[] memoryWeights, NeuronType typeNeuron)
        {
            type = typeNeuron;
            weights = memoryWeights; // веса пришли из слоя (из файла или случайные)
        }

        public void Activator(double[] i) // прямой проход одного нейрона
        {
            inputs = i; //i — вектор входов,  запоминаем входы для обратного прохода 
            double sum = weights[0]; // начинаем сумму с порога w0 

            for (int j = 0; j < inputs.Length; j++)
            {
                sum += inputs[j] * weights[j+1]; // + x[j]·w[j] (сдвиг на 1 из-за порога)
            }

            //теперь sum = s - локальное поле нейрона 
            switch (type)
            {
                case NeuronType.Hidden:
                    output = tgh(sum); //метод в соответствии с инд. заданием (// y = th(s))
                    derivative = hyperFun_Derivativator(sum);  // f'(s)
                    break;

                case NeuronType.Output:
                    output = Exp(sum);
                    derivative = Exp(sum);// только числитель Softmax, тк деление в OutputLayer
                                                             // Деление на сумму по всем выходам делает OutputLayer, 
                                                             // т.к. отдельный нейрон не знает значений соседей
                    break;

            }
        }

        //гиперболический тангенс через экспоненты: 
        //th(s) = (e^s - e^-s) / (e^s + e^-s). Значение лежит в интервале (-1; 1).
        private double tgh(double sum)
        {

            return 1.0-2.0/(Exp(2.0*sum)+1.0); // формула через экспоненту
        }

        private double hyperFun_Derivativator(double sum)
        {
            return 1 - output * output;   // th'(s) = 1 - th^2(s)
        }


    }
}
